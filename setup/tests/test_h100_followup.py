"""Queue semantics, two-job coverage, and clean deadline/resume behavior."""
import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

try:
    import networkx
except ImportError:
    networkx = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'AQA-Bench'))
from aqa.state_injection import TraversalState, make_injector
from setup.manifest import ManifestError, load_yaml, validate_protocol
from setup.runner import h100_campaign as campaign


class QueueTests(unittest.TestCase):
    def test_fifo_discovery_deduplicates_and_does_not_reveal_unseen_neighbors(self):
        graph = {0: [2, 1], 1: [0, 4, 3], 2: [0, 5], 3: [1], 4: [1], 5: [2]}
        state = TraversalState(current_node=0, visited={0}, adjacency=graph)
        self.assertEqual(state.bfs_queue, [1, 2])
        state.update(1, graph)
        self.assertEqual(state.bfs_queue, [2, 3, 4])
        state.update(2, graph)
        self.assertEqual(state.bfs_queue, [3, 4, 5])
        state.update(0, graph)  # a permitted revisit must not duplicate anything
        self.assertEqual(state.bfs_queue, [3, 4, 5])
        state.update(4, graph)  # valid out-of-order action: remove actual move
        self.assertEqual(state.bfs_queue, [3, 5])
        state.update(3, graph)
        state.update(5, graph)
        self.assertEqual(state.bfs_queue, [])

    def test_queue_opt_in_for_all_reminders_and_raw_stays_empty(self):
        state = TraversalState(current_node=0, visited={0}, adjacency={0: [2, 1]})
        for condition in ('recency_repeat', 'registry', 'vi'):
            self.assertNotIn('queue', make_injector(condition).inject(state))
            injector = make_injector(condition, include_bfs_queue=True)
            injector.record_model_output(state, 'missing')
            self.assertIn('[1, 2]', injector.inject(state))
            self.assertIn('queue', injector.inject(state))
            # Retrying without an accepted action leaves the injected queue alone.
            self.assertEqual(state.bfs_queue, [1, 2])
        self.assertEqual(make_injector('raw', include_bfs_queue=True).inject(state), '')
        state.bfs_queue = []
        self.assertIn('bfs_queue: []', make_injector('registry', include_bfs_queue=True).inject(state))

    @unittest.skipIf(networkx is None, 'requires the client networkx dependency')
    def test_real_bfs_loop_injects_queue_and_preserves_it_on_invalid_retry(self):
        from aqa.benchmarks.bfs import BFS
        from aqa.state_injection import make_injector
        prompts = []
        moves = iter([99, 1, 2, 3, 4])

        def model(prompt):
            prompts.append(prompt)
            return str(next(moves))

        benchmark = BFS(node_num=5, verbose=False, max_retry=1,
                        injector=make_injector('registry', include_bfs_queue=True))
        try:
            benchmark.reset({'nodes': [0, 1, 2, 3, 4],
                             'edges': [(0, 2), (0, 1), (1, 4), (1, 3)]})
            self.assertEqual(benchmark._test_no_tf(model), [1, 2, 3, 4])
        finally:
            benchmark.close()
        expected = [[1, 2], [1, 2], [2, 3, 4], [3, 4], [4]]
        self.assertEqual(len(prompts), len(expected))
        for prompt, queue in zip(prompts, expected):
            self.assertIn(f'bfs_queue: {queue}', prompt)

    def test_bad_injection_config_rejected(self):
        protocol = load_yaml(ROOT / 'setup/configs/experiments/bfs_queue_h100.yaml')
        for injection in ({'include_bfs_queue': 'yes'}, {'include_queue': True}, None, {}):
            with self.subTest(injection=injection), self.assertRaises(ManifestError):
                validate_protocol({**protocol, 'state_injection': injection})


class H100Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config_path = ROOT / 'setup/configs/h100_followup.yaml'
        cls.config, cls.entries = campaign.prepare(ROOT, cls.config_path)

    def test_two_disjoint_jobs_cover_full_complementary_matrix(self):
        self.assertEqual(len(self.entries), 48)
        sets = [{e['manifest']['run_id'] for e in self.entries if e['lane'] == lane} for lane in (0, 1)]
        self.assertFalse(sets[0] & sets[1])
        self.assertEqual(len(sets[0] | sets[1]), 48)
        for lane in (0, 1):
            selected = [e for e in self.entries if e['lane'] == lane]
            self.assertEqual(sum(len(c['dataset']['indices']) for e in selected for c in e['manifest']['cells']), 16000)
        counts = {}
        selections = {}
        for e in self.entries:
            m = e['manifest']
            if e['variant'] in {'dfs_no_stack', 'bfs_queue'}:
                task = 'bfs' if e['variant'] == 'bfs_queue' else 'dfs'
                self.assertEqual({c['task'] for c in m['cells']}, {task})
                self.assertEqual(m['state_injection']['include_bfs_queue'], task == 'bfs')
                self.assertNotIn('model_memory', m)
            else:
                self.assertEqual({c['task'] for c in m['cells']}, {'bfs', 'dfs'})
                self.assertFalse(m['state_injection']['include_bfs_queue'])
                self.assertEqual(m['model_memory']['mode'],
                                 'injection' if e['variant'] == 'memory_injection' else 'memory_only')
            self.assertFalse(m['state_injection']['include_dfs_stack'])
            self.assertEqual(m['serving']['gpu_memory_utilization'], .95)
            self.assertEqual(m['serving']['max_num_seqs'], 64)
            self.assertEqual(m['execution']['trajectory_concurrency'], 64)
            for c in m['cells']:
                self.assertEqual(len(c['dataset']['indices']), 200)
                counts[e['variant']] = counts.get(e['variant'], 0) + 200
                key = (m['bundle']['model'], c['task'], c['difficulty'])
                self.assertEqual(selections.setdefault(key, c['dataset']), c['dataset'])
        self.assertEqual(counts, {'dfs_no_stack': 12800, 'bfs_queue': 12800,
                                  'memory_injection': 3200, 'memory_only': 3200})
        with patch.dict(os.environ, {"USER": "user7"}):
            commands = list(campaign.submission_commands(ROOT, self.config_path, self.config, [0, 1]))
        self.assertEqual(len(commands), 2)
        self.assertTrue(all('--time=20:00:00' in c and '--gres=gpu:h100:1' in c for c in commands))

    def test_existing_campaign_refuses_changed_protocol_or_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = {**self.config, 'run_root': tmp}
            campaign.write_plan(config, self.entries)
            campaign.write_plan(config, self.entries)
            with self.assertRaises(ManifestError):
                campaign.write_plan({**config, 'checkpoint_after_seconds': 60000}, self.entries)

    def run_fake_lane(self, tmp, behavior, all_variants=False):
        from setup.tests.test_state_and_judge import _install_vllm_wrapper_test_doubles
        _install_vllm_wrapper_test_doubles()
        from aqa.benchmarks.benchmark import clear_checkpoint_request
        self.addCleanup(clear_checkpoint_request)
        config = {**self.config, 'run_root': tmp}
        # Two models are sufficient to check stop propagation across servers.
        variants = list(config['protocols']) if all_variants else ['dfs_no_stack']
        entries = [next(e for e in self.entries if e['manifest']['bundle']['model'] == model
                        and e['variant'] == variant)
                   for model in config['lanes'][0] for variant in variants]
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch('setup.runner.serve.vllm_args', return_value=['fake-server']))
            stack.enter_context(patch('setup.runner.serve.vllm_environment', return_value={}))
            stack.enter_context(patch.object(campaign, 'cuda_preflight'))
            stack.enter_context(patch.object(campaign, '_configure_console_logging'))
            stack.enter_context(patch.object(campaign, 'wait_for_server', return_value=True))
            cleanup = stack.enter_context(patch.object(campaign, 'stop_server'))
            started = stack.enter_context(patch.object(campaign.subprocess, 'Popen', return_value=MagicMock()))
            runner = stack.enter_context(patch.object(campaign, 'run_bundle', side_effect=behavior))
            campaign.execute_lane(ROOT, config, entries, 0)
        return json.loads((Path(tmp) / 'lane-0.status.json').read_text()), runner, started, cleanup

    def test_checkpoint_stops_lane_and_never_marks_it_complete(self):
        def checkpoint(**kwargs):
            kwargs['on_checkpoint_request']()
            return {'state': 'segment_complete'}
        with tempfile.TemporaryDirectory() as tmp:
            status, runner, started, cleanup = self.run_fake_lane(tmp, checkpoint)
        self.assertEqual(status['state'], 'checkpointed')
        self.assertEqual(len(status['remaining_runs']), 2)
        self.assertEqual(runner.call_count, 1)
        self.assertEqual(started.call_count, 1)
        self.assertEqual(cleanup.call_count, 1)

    def test_completed_lane_skips_all_gpu_work_on_rerun(self):
        def complete(**kwargs):
            m = kwargs['manifest']
            run_dir = campaign._run_directory(kwargs['output_root'], m)
            for c in m['cells']:
                p = run_dir / 'cells' / c['task'] / c['difficulty'] / c['condition'] / c['history_policy'] / 'results_final.json'
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text('{}')
            return {'state': 'complete'}
        with tempfile.TemporaryDirectory() as tmp:
            status, runner, started, cleanup = self.run_fake_lane(tmp, complete)
            self.assertEqual(status['state'], 'complete')
            self.assertEqual(started.call_count, 2)
            status, runner, started, cleanup = self.run_fake_lane(tmp, complete)
            self.assertEqual(status['state'], 'complete')
            self.assertEqual(runner.call_count, 0)
            self.assertEqual(started.call_count, 0)

    def test_failure_cleans_up_server_and_records_failed_lane(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, 'test failure'):
                self.run_fake_lane(tmp, RuntimeError('test failure'))
            status = json.loads((Path(tmp) / 'lane-0.status.json').read_text())
            self.assertEqual(status['state'], 'failed')

    def test_all_four_variants_reuse_each_model_server_and_resume(self):
        def complete(**kwargs):
            m = kwargs['manifest']
            run_dir = campaign._run_directory(kwargs['output_root'], m)
            for c in m['cells']:
                p = run_dir / 'cells' / c['task'] / c['difficulty'] / c['condition'] / c['history_policy'] / 'results_final.json'
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text('{}')
            return {'state': 'complete'}

        def checkpoint_after_one(**kwargs):
            if kwargs['output_root'].name == 'dfs_no_stack':
                return complete(**kwargs)
            kwargs['on_checkpoint_request']()
            return {'state': 'segment_complete'}

        with tempfile.TemporaryDirectory() as tmp:
            status, runner, started, _ = self.run_fake_lane(tmp, checkpoint_after_one, all_variants=True)
            self.assertEqual(status['state'], 'checkpointed')
            self.assertEqual(len(status['remaining_runs']), 7)
            self.assertEqual(started.call_count, 1)
            status, runner, started, cleanup = self.run_fake_lane(tmp, complete, all_variants=True)
            self.assertEqual(status['state'], 'complete')
            self.assertEqual(runner.call_count, 7)
            self.assertEqual(started.call_count, 2)
            self.assertEqual(cleanup.call_count, 2)
            for model in self.config['lanes'][0]:
                variants = {call.kwargs['output_root'].name for call in runner.call_args_list
                            if call.kwargs['manifest']['bundle']['model'] == model}
                expected = set(self.config['protocols'])
                if model == self.config['lanes'][0][0]:
                    expected.remove('dfs_no_stack')
                self.assertEqual(variants, expected)
