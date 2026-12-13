"""Guard the follow-up's information symmetry and frozen historical protocol."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'AQA-Bench'))
from aqa.state_injection import TraversalState, make_injector
from setup.docker.campaign import manifests, PROTOCOL, SPLIT
from setup.manifest import materialize_manifest
from setup.runner.serve import vllm_args


class DFSFollowupTests(unittest.TestCase):
    def test_all_injected_conditions_are_symmetric_even_after_correction(self):
        states = [TraversalState(current_node=1, visited={0, 1},
                                 path_history=[0, 1], adjacency={0: [1], 1: [0]},
                                 algorithm=task) for task in ('bfs', 'dfs')]
        states[1].dfs_stack = [0, 1]
        for condition in ('recency_repeat', 'registry', 'vi'):
            injectors = [make_injector(condition, include_dfs_stack=False) for _ in states]
            for state, injector in zip(states, injectors):
                injector.record_model_output(state, 'missing report')
            texts = [i.inject(s) for i, s in zip(injectors, states)]
            self.assertEqual(texts[0], texts[1])
            self.assertNotIn('stack', texts[1].lower())
            self.assertIn('1', texts[1])
        self.assertIn('dfs_stack', make_injector('registry').inject(states[1]))

    def test_matrix_preserves_graphs_and_separates_manifests(self):
        followup = manifests(ROOT)
        self.assertEqual(len(followup), 16)
        self.assertEqual(sum(len(c['dataset']['indices']) for m in followup for c in m['cells']), 12800)
        for new in followup:
            old = materialize_manifest(
                project_root=ROOT,
                protocol_path=ROOT / 'setup/configs/experiments/slm_long_horizon_vi_v1.yaml',
                split_path=ROOT / SPLIT, bundle_index=new['bundle_index'])
            self.assertEqual(new['cells'], [c for c in old['cells'] if c['task'] == 'dfs'])
            self.assertNotEqual(new['run_id'], old['run_id'])
            self.assertNotIn('state_injection', old)
            self.assertFalse(new['state_injection']['include_dfs_stack'])
            self.assertEqual(new['generation'], old['generation'])
            args = vllm_args(new, ROOT, 8000)
            self.assertEqual(args[args.index('--gpu-memory-utilization') + 1], '0.7')
            self.assertIn(new['model']['revision'], args)

    def test_full_5090_campaign_contains_both_complementary_followups(self):
        full = manifests(ROOT, campaign='full')
        self.assertEqual(len(full), 16)
        self.assertEqual(sum(len(c['dataset']['indices']) for m in full for c in m['cells']), 25600)
        for m in full:
            self.assertEqual({c['task'] for c in m['cells']}, {'bfs', 'dfs'})
            self.assertEqual(m['state_injection'], {
                'include_dfs_stack': False, 'include_bfs_queue': True,
            })
            self.assertEqual(m['serving']['gpu_memory_utilization'], 0.70)
            self.assertEqual(m['execution']['trajectory_concurrency'], 16)
            old = materialize_manifest(
                project_root=ROOT,
                protocol_path=ROOT / 'setup/configs/experiments/slm_long_horizon_vi_v1.yaml',
                split_path=ROOT / SPLIT, bundle_index=m['bundle_index'])
            self.assertEqual(m['cells'], old['cells'])
            self.assertEqual(m['generation'], old['generation'])
            self.assertNotEqual(m['run_id'], old['run_id'])
