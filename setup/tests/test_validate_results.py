from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from setup.scripts.validate_results import validate_run


class ResultValidationTests(unittest.TestCase):
    def _write_run(self, root: Path, dataset_index: int = 7) -> Path:
        run_dir = root / "run"
        cell = {
            "task": "bfs",
            "difficulty": "normal",
            "condition": "raw",
            "history_policy": "retain",
            "dataset": {"indices": [7]},
        }
        manifest = {
            "run_id": "test-run",
            "manifest_sha256": "a" * 64,
            "bundle": {"model": "qwen3_17b"},
            "prompt": {"prompt_sha256": "b" * 64},
            "generation_profile": "greedy_baseline",
            "generation": {"thinking": True},
            "cells": [cell],
        }
        objective = {
            "completed": True,
            "completion": 1,
            "valid_moves": 1,
            "valid_move_rate": 1.0,
            "traversal_correctness": 1.0,
            "failure_type": "none",
            "rounds": 1,
            "error_streaks": 0,
            "recoveries_after_error": 0,
            "recovery_rate": 0.0,
            "attempts": [{"round": 1, "outcome": "valid_move"}],
        }
        result = {
            "single_results": [
                {
                    "metric": {"acc": 1.0},
                    "objective": objective,
                    "env": {"dataset_index": dataset_index},
                    "output": {"answer_list": [1]},
                    "history": {
                        "model_history": [["prompt", "\\boxed{1}"]],
                        "reasoning_history": [""],
                        "request_history": [],
                    },
                }
            ]
        }
        result_dir = run_dir / "cells" / "bfs" / "normal" / "raw" / "retain"
        result_dir.mkdir(parents=True)
        (run_dir / "manifest.resolved.json").write_text(json.dumps(manifest), encoding="utf-8")
        (result_dir / "results_final.json").write_text(json.dumps(result), encoding="utf-8")
        return run_dir

    def test_completed_run_with_objectives_and_indices_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            report, errors = validate_run(self._write_run(Path(directory)))
        self.assertEqual(errors, [])
        self.assertEqual(report["cells"][0]["completion_rate"], 1.0)

    def test_wrong_dataset_index_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            _, errors = validate_run(self._write_run(Path(directory), dataset_index=8))
        self.assertTrue(any("dataset indices" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
