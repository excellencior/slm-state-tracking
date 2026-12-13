"""Regression tests for the versioned, matched retry-observation control rerun."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AQA-Bench"))
try:
    import networkx
    HAS_NETWORKX = hasattr(networkx, "Graph")
except ImportError:
    HAS_NETWORKX = False

from setup.manifest import load_yaml, validate_protocol, ManifestError
from setup.runner.h100_campaign import prepare
from setup.llm_judge.agy_runner import verify_frozen_contract
from setup.llm_judge.sampling import RETRY_OBSERVATION_ARMS, RETRY_OBSERVATION_DESIGN, validate_catalog


class RetryObservationTests(unittest.TestCase):
    @unittest.skipUnless(HAS_NETWORKX, "requires real networkx; also run in H100 environment")
    def test_retry_after_accepted_move_reissues_current_observation_only(self):
        from aqa.benchmarks.bfs import BFS
        from aqa.benchmarks.dfs import DFS
        from aqa.state_injection import make_injector
        graph = {"nodes": list(range(5)), "edges": [(0, 2), (0, 1), (1, 4), (1, 3)]}
        for cls in (BFS, DFS):
            for condition in ("raw", "registry"):
                for history in ("retain", "no_history"):
                    for invalid in ("99", "not a node"):
                        for policy in ("legacy_feedback_only", "current_observation_v1"):
                            with self.subTest(task=cls.__name__, condition=condition, history=history, invalid=invalid, policy=policy):
                                prompts = []
                                accepted = [1, 2, 3, 4] if cls is BFS else [1, 3, 1, 4, 1, 0, 2]
                                moves = iter(["1", invalid] + [str(n) for n in accepted[1:]])
                                def model(prompt, **kwargs):
                                    prompts.append((prompt, kwargs))
                                    return next(moves)
                                bench = cls(node_num=5, verbose=False, max_retry=1,
                                            history_policy=history, retry_observation_policy=policy,
                                            injector=make_injector(condition, include_bfs_queue=True, include_dfs_stack=True))
                                try:
                                    bench.reset(graph)
                                    self.assertEqual(bench._test_no_tf(model), accepted)
                                finally:
                                    bench.close()
                                before, retry = prompts[1][0], prompts[2][0]
                                observation = "Adjacent nodes: [0, 4, 3]"
                                self.assertIn(observation, before)
                                if policy == "current_observation_v1":
                                    self.assertIn(observation, retry)
                                    self.assertNotIn("Adjacent nodes: [2, 1]", retry)
                                else:
                                    self.assertNotIn("Adjacent nodes:", retry)
                                if condition == "registry":
                                    self.assertEqual(before.split("Adjacent nodes:")[0].strip(), retry.split("\n\n")[0].strip())
                                else:
                                    self.assertNotIn("visited:", retry)
                                    self.assertNotIn("bfs_queue:", retry)
                                self.assertEqual(prompts[2][1].get("omit_history", False), history == "no_history")

    def test_scope_and_protocol_only_change(self):
        config, entries = prepare(ROOT, ROOT / "setup/configs/h100_retry_observation.yaml")
        self.assertEqual(len(entries), 32)
        for lane in (0, 1):
            self.assertEqual(sum(len(c["dataset"]["indices"]) for e in entries if e["lane"] == lane
                                 for c in e["manifest"]["cells"]), 6400)
        for arm in ("raw", "oracle"):
            old = load_yaml(ROOT / f"setup/configs/experiments/memory_v2_{arm}_anchor_h100.yaml")
            new = load_yaml(ROOT / f"setup/configs/experiments/retry_observation_{arm}_h100.yaml")
            self.assertEqual(new["execution"].pop("retry_observation_policy"), "current_observation_v1")
            self.assertEqual(old, new)
        for e in entries:
            m = e["manifest"]
            old_path = ROOT / "latest_run/memory_responsibility_h100" / e["variant"] / "manifests" / f"bundle-{m['bundle_index']:02d}.json"
            if old_path.exists():
                old = json.loads(old_path.read_text())
                for key in ("cells", "model", "generation", "serving", "checkpointing", "state_injection", "split_sha256"):
                    self.assertEqual(m[key], old[key], key)
                self.assertEqual(m["prompt"]["instructions"], old["prompt"]["instructions"])
                self.assertEqual(m["prompt"]["prompt_sha256"], old["prompt"]["prompt_sha256"])
                self.assertNotEqual(m["run_id"], old["run_id"])
        invalid = load_yaml(ROOT / "setup/configs/experiments/retry_observation_raw_h100.yaml")
        invalid["execution"]["retry_observation_policy"] = "typo"
        with self.assertRaises(ManifestError):
            validate_protocol(invalid)

    def test_judge_contract_and_inventory(self):
        from setup.llm_judge.sampling import EXPECTED_MODELS, EXPECTED_TASKS, EXPECTED_DIFFICULTIES
        verify_frozen_contract()
        catalog = {(model, task, difficulty, arm, history): [{"dataset_index": i} for i in range(200)]
                   for model in EXPECTED_MODELS for task in EXPECTED_TASKS
                   for difficulty in EXPECTED_DIFFICULTIES for arm, history in RETRY_OBSERVATION_ARMS}
        self.assertEqual(len(catalog), 64)
        self.assertEqual(len(validate_catalog(catalog, design=RETRY_OBSERVATION_DESIGN)), 4)
        catalog.pop(next(iter(catalog)))
        with self.assertRaises(ValueError):
            validate_catalog(catalog, design=RETRY_OBSERVATION_DESIGN)


if __name__ == "__main__":
    unittest.main()
