"""Model-owned memory, exact context isolation, and matched H100 follow-up."""
import json
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AQA-Bench"))
try:
    import networkx
    import loguru
    import openai
except ImportError:
    from setup.tests.test_state_and_judge import _install_vllm_wrapper_test_doubles
    _install_vllm_wrapper_test_doubles()
    import networkx

from aqa.models.working_memory import WorkingMemory, serialize_memory
from aqa.models.vllm_model import VLLMModel
from setup.manifest import load_yaml, materialize_manifest, ManifestError, validate_protocol
from setup.runner.h100_campaign import prepare, submission_commands


def response(text):
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=text))],
        usage=types.SimpleNamespace(model_dump=lambda: {"total_tokens": 10}),
    )


class MemoryTests(unittest.TestCase):
    def test_arbitrary_content_replacement_and_rejection(self):
        memory = WorkingMemory(80, len)
        answer, event = memory.accept('{"next_node":1,"memory":{"a":[true,null,{"x":"y"}]}}')
        self.assertEqual(answer, r'\boxed{1}')
        self.assertEqual(event['memory_status'], 'accepted')
        self.assertEqual(memory.value, {"a": [True, None, {"x": "y"}]})
        original = memory.value
        for bad in [
            '```json\n{"next_node":1,"memory":{}}\n```',
            '{"next_node":true,"memory":{}}',
            '{"next_node":1.0,"memory":{}}',
            '{"next_node":-1,"memory":{}}',
            '{"next_node":1,"memory":[]}',
            '{"next_node":1,"memory":{},"extra":1}',
            '{"next_node":1,"memory":{"a":1,"a":2}}',
            '{"next_node":1,"memory":{"x":NaN}}',
            '{"next_node":1,"memory":{"x":1e999}}',
            json.dumps({"next_node": 1, "memory": {"large": "a" * 100}}),
        ]:
            answer, event = memory.accept(bad)
            self.assertEqual(answer, '[INVALID_MEMORY_RESPONSE]')
            self.assertEqual(event['memory_status'], 'rejected')
            self.assertEqual(memory.value, original)
        memory.accept('{"next_node":2,"memory":{}}')
        self.assertEqual(memory.value, {})
        self.assertIsNone(memory.error)

    def test_budget_boundary_and_errors_are_visible(self):
        memory = WorkingMemory(2, len)
        self.assertEqual(memory.accept('{"next_node":1,"memory":{}}')[1]['memory_tokens'], 2)
        memory.accept('{"next_node":1,"memory":{"x":1}}')
        self.assertIn('Memory response rejected:', memory.inject('Adjacent nodes: [1].'))
        self.assertEqual(memory.value, {})

    def test_tokenizer_failure_is_not_scored_as_model_failure(self):
        def broken(_):
            raise RuntimeError('tokenizer failed')
        with self.assertRaises(RuntimeError):
            WorkingMemory(100, broken).accept('{"next_node":1,"memory":{}}')

    def make_model(self, mode, replies):
        fake = patch('aqa.models.vllm_model.OpenAI').start()
        self.addCleanup(patch.stopall)
        client = fake.return_value
        client.chat.completions.create.side_effect = [response(r) for r in replies]
        tokenizer = types.SimpleNamespace(encode=lambda text, **kw: list(text))
        with patch('aqa.models.working_memory.memory_tokenizer', return_value=tokenizer):
            model = VLLMModel('fake', model_memory={
                'mode': mode, 'max_tokens': 1024, 'tokenizer_path': '/unused'})
        self.addCleanup(model.close)
        model.reset('Canonical task plus memory instructions')
        return model, client

    def test_history_modes_preserve_logs_but_send_different_context(self):
        for mode, expected in [('injection', 4), ('memory_only', 2)]:
            with self.subTest(mode=mode):
                texts = ['{"next_node":1,"memory":{"note":"first"}}',
                         '{"next_node":2,"memory":{"note":"second"}}']
                model, client = self.make_model(mode, texts)
                self.assertEqual(model('Current node: 0.'), r'\boxed{1}')
                model('Current node: 1.')
                messages = client.chat.completions.create.call_args.kwargs['messages']
                self.assertEqual(len(messages), expected)
                self.assertIn('"note":"first"', messages[-1]['content'])
                self.assertEqual(len(model.history), 2)
                self.assertEqual(len(model.request_history), 2)
                self.assertEqual(model.history[-1][1], texts[-1])
                self.assertEqual(model.request_history[-1]['model_memory']['memory_after'], {'note': 'second'})
                model.reset('Next problem')
                self.assertEqual(model.working_memory.value, {})
                self.assertEqual(model.history, [])

    @unittest.skipUnless(hasattr(networkx, 'Graph'), 'requires real networkx')
    def test_real_bfs_and_dfs_loops_with_invalid_action_and_format_retry(self):
        from aqa.benchmarks.bfs import BFS
        from aqa.benchmarks.dfs import DFS
        for cls, moves in [(BFS, [1, 2, 3, 4]), (DFS, [1, 3, 1, 4, 1, 0, 2])]:
            for mode in ['injection', 'memory_only']:
                with self.subTest(task=cls.__name__, mode=mode):
                    replies = ['not JSON', '{"next_node":99,"memory":{"attempt":99}}']
                    replies += [json.dumps({'next_node': n, 'memory': {'step': i}})
                                for i, n in enumerate(moves)]
                    model, client = self.make_model(mode, replies)
                    bench = cls(node_num=5, verbose=False, max_retry=2,
                                history_policy='retain' if mode == 'injection' else 'memory_only')
                    try:
                        bench.reset({'nodes': [0, 1, 2, 3, 4],
                                     'edges': [(0, 1), (0, 2), (1, 3), (1, 4)]})
                        result = bench._test_no_tf(model)
                        self.assertEqual(result, moves)
                        self.assertEqual(bench.calc_metric_no_tf(result)['acc'], 1.0)
                        prompts = [call.kwargs['messages'][-1]['content']
                                   for call in client.chat.completions.create.call_args_list]
                        self.assertIn('"attempt":99', prompts[2])
                        self.assertIn('outcome: invalid_action', prompts[2])
                        self.assertIn('Current node: 0.', prompts[2])
                        self.assertIn('Adjacent nodes:', prompts[2])
                        self.assertNotIn('visited:', prompts[2])
                    finally:
                        bench.close()


class MemoryCampaignTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {'USER': 'test-user'})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_variants_match_original_graphs_and_preserve_v1_execution(self):
        old = materialize_manifest(project_root=ROOT,
            protocol_path=ROOT/'setup/configs/experiments/slm_long_horizon_vi_v1.yaml',
            split_path=ROOT/'setup/configs/splits/traversal_v1.json', bundle_index=0)
        original = load_yaml(ROOT/'setup/configs/prompts/p1_concise_legacy.yaml')['instructions']
        config, entries = prepare(ROOT, ROOT/'setup/configs/h100_followup.yaml')
        entries = [e for e in entries if e['variant'].startswith('memory_')]
        self.assertEqual(len(entries), 16)
        self.assertEqual(sum(len(c['dataset']['indices']) for e in entries for c in e['manifest']['cells']), 6400)
        for e in entries:
            m = e['manifest']
            self.assertEqual(m['execution']['trajectory_concurrency'], 64)
            self.assertEqual(m['serving']['max_num_seqs'], 64)
            self.assertEqual(m['serving']['gpu_memory_utilization'], 0.95)
            for task, text in m['prompt']['instructions'].items():
                steps = original[task].split('### CURRENT TURN EXECUTION:')[1].split('### OUTPUT FORMAT:')[0].strip()
                self.assertIn(steps, text)
                self.assertNotIn('{{', text)
            if m['bundle']['difficulty'] == 'normal':
                for cell in m['cells']:
                    reference = next(c for c in old['cells'] if c['task'] == cell['task'])
                    self.assertEqual(cell['dataset'], reference['dataset'])
        commands = list(submission_commands(ROOT, ROOT/'setup/configs/h100_followup.yaml', config, [0, 1]))
        self.assertEqual(len(commands), 2)
        self.assertIn('--time=20:00:00', commands[0])

    def test_environment_paths_propagate_to_jobs(self):
        with patch.dict(os.environ, {'H100_RUN_ROOT': '/tmp/new-combined-run'}):
            config, _ = prepare(ROOT, ROOT/'setup/configs/h100_followup.yaml')
        command = next(submission_commands(ROOT, ROOT/'setup/configs/h100_followup.yaml', config, [0]))
        self.assertEqual(config['run_root'], '/tmp/new-combined-run')
        self.assertIn('H100_RUN_ROOT=/tmp/new-combined-run', next(a for a in command if a.startswith('--export=')))

    def test_reject_conflicting_history_and_ground_truth_injection(self):
        path = ROOT/'setup/configs/experiments/model_memory_memory_only_h100.yaml'
        for field, value in [('history_policies', ['retain']),
                             ('conditions', ['registry']),
                             ('state_injection', {'include_bfs_queue': True})]:
            protocol = load_yaml(path)
            protocol[field] = value
            with self.assertRaises(ManifestError):
                validate_protocol(protocol)

    def test_model_configuration_reaches_every_worker(self):
        from setup.runner.run_matrix import _configure_model
        _, entries = prepare(ROOT, ROOT/'setup/configs/h100_followup.yaml')
        manifest = next(e['manifest'] for e in entries if e['variant'] == 'memory_injection')
        with patch('setup.runner.serve._resolve_model_artifact', return_value=(str(ROOT), 'test-model')):
            config = _configure_model(manifest, 'http://localhost:8000/v1')
        for _ in range(2):
            params = config.get_generation_params(thinking=True)
            self.assertEqual(params['model_memory']['max_tokens'], 1024)
            self.assertEqual(params['model_memory']['mode'], 'injection')


if __name__ == '__main__':
    unittest.main()
