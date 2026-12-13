from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from setup.llm_judge.sampling import (
    COMBINED_FOLLOWUP_ARMS,
    COMBINED_FOLLOWUP_DESIGN,
    EXPECTED_CONDITIONS,
    EXPECTED_DIFFICULTIES,
    EXPECTED_HISTORIES,
    EXPECTED_MODELS,
    EXPECTED_TASKS,
    MEMORY_V2_ARMS,
    MEMORY_V2_DESIGN,
    MEMORY_V2_MODEL_NAMES,
    MEMORY_HISTORY_NEUTRAL_ARMS,
    MEMORY_HISTORY_NEUTRAL_DESIGN,
    build_sample_manifest,
)
from setup.llm_judge.extract import (
    _contrast_row,
    _memory_v2_arm_contrasts,
    _quadratic_weighted_kappa,
)
from setup.llm_judge.pipeline import campaign_status
from setup.llm_judge.repeat_selection import DEFAULT_REPEAT_SEED, select_repeat_ids


class JudgeSamplingTests(unittest.TestCase):
    def test_status_reports_repeat_quota_wait_separately_from_primary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            blind_ids = [f"case-{index}" for index in range(20)]
            (root / "campaign.json").write_text(json.dumps({
                "package_count": 20,
                "packages": [{"blind_id": blind_id} for blind_id in blind_ids],
            }), encoding="utf-8")
            for blind_id in blind_ids:
                attempt = root / "judgments" / blind_id / "attempt_001"
                attempt.mkdir(parents=True)
                (attempt / "judgment.json").write_text("{}", encoding="utf-8")
            repeated = sorted(select_repeat_ids(
                blind_ids, fraction=0.10, seed=DEFAULT_REPEAT_SEED,
            ))
            complete = root / "judgments" / repeated[0] / "attempt_002"
            complete.mkdir()
            (complete / "judgment.json").write_text("{}", encoding="utf-8")
            waiting = root / "judgments" / repeated[1] / "attempt_002"
            waiting.mkdir()
            (waiting / "attempt_status.json").write_text(
                json.dumps({"state": "waiting_for_quota"}), encoding="utf-8",
            )
            status = campaign_status(root)
            self.assertEqual(status["complete"], 20)
            self.assertEqual(status["repeat"]["total"], 2)
            self.assertEqual(status["repeat"]["complete"], 1)
            self.assertEqual(status["repeat"]["waiting_for_quota"], 1)

    def test_status_reports_primary_quota_wait(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "campaign.json").write_text(json.dumps({
                "package_count": 1,
                "packages": [{"blind_id": "case-0"}],
            }), encoding="utf-8")
            attempt = root / "judgments" / "case-0" / "attempt_001"
            attempt.mkdir(parents=True)
            (attempt / "attempt_status.json").write_text(
                json.dumps({"state": "waiting_for_quota"}), encoding="utf-8",
            )
            status = campaign_status(root)
            self.assertEqual(status["waiting_for_quota"], 1)
            self.assertEqual(status["stale_or_incomplete"], 0)

    def test_combined_followup_design_selects_3200_from_32k(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"env": {"dataset_index": index}} for index in range(200)]
            payload = json.dumps({"single_results": rows})
            counter = 0
            for condition, history in sorted(COMBINED_FOLLOWUP_ARMS):
                variant = (
                    "memory_injection" if condition == "model_memory_injection"
                    else "memory_only" if condition == "model_memory_only"
                    else None
                )
                source_condition = "raw" if variant else condition
                for raw_model in MEMORY_V2_MODEL_NAMES:
                    for difficulty in EXPECTED_DIFFICULTIES:
                        task_groups = (
                            [sorted(EXPECTED_TASKS)]
                            if variant
                            else [[task] for task in sorted(EXPECTED_TASKS)]
                        )
                        for tasks in task_groups:
                            counter += 1
                            run_id = f"followup-{counter}"
                            task_variant = variant or (
                                "bfs_queue" if tasks == ["bfs"] else "dfs_no_stack"
                            )
                            manifest_cells = []
                            for task in tasks:
                                cell = {
                                    "task": task,
                                    "difficulty": difficulty,
                                    "condition": source_condition,
                                    "history_policy": history,
                                    "dataset": {"indices": list(range(200))},
                                }
                                manifest_cells.append(cell)
                                result = (
                                    root / task_variant / "results" / "v1" / run_id / "cells"
                                    / task / difficulty / source_condition / history
                                    / "results_final.json"
                                )
                                result.parent.mkdir(parents=True, exist_ok=True)
                                result.write_text(payload, encoding="utf-8")
                            manifest_path = (
                                root / task_variant / "manifests" / f"bundle-{counter:03d}.json"
                            )
                            manifest_path.parent.mkdir(parents=True, exist_ok=True)
                            manifest_path.write_text(json.dumps({
                                "run_id": run_id,
                                "bundle": {"model": raw_model},
                                "cells": manifest_cells,
                            }), encoding="utf-8")
            sample = build_sample_manifest(
                root, seed=20260915, sample_size=20, reserve_size=20,
                design=COMBINED_FOLLOWUP_DESIGN,
            )
            self.assertEqual(sample["population_trajectories"], 32000)
            self.assertEqual(sample["population_cells"], 160)
            self.assertEqual(sample["selected_trajectories"], 3200)

    def test_memory_v2_arm_contrast_uses_raw_history_reference(self):
        base = {"model": "m", "task": "bfs", "difficulty": "normal", "dataset_index": 3}
        rows = [
            {**base, "condition": "raw_anchor", "history_policy": "retain", "judge_score_mean": 2},
            {**base, "condition": "free_memory_only", "history_policy": "memory_only", "judge_score_mean": 4},
        ]
        contrasts = _memory_v2_arm_contrasts(rows)
        score = next(row for row in contrasts if row["metric"] == "judge_score_mean")
        self.assertEqual(score["n_pairs"], 1)
        self.assertEqual(score["mean_delta_treatment_minus_reference"], 2.0)

    def test_paired_contrast_matches_dataset_ids_and_respects_direction(self):
        treatment = [
            {"task": "bfs", "difficulty": "hard", "dataset_index": 1, "score": 1},
            {"task": "bfs", "difficulty": "hard", "dataset_index": 2, "score": 3},
        ]
        reference = [
            {"task": "bfs", "difficulty": "hard", "dataset_index": 2, "score": 1},
            {"task": "bfs", "difficulty": "hard", "dataset_index": 1, "score": 2},
        ]
        result = _contrast_row(treatment, reference, "score", {})
        self.assertEqual(result["n_pairs"], 2)
        self.assertEqual(result["mean_delta_treatment_minus_reference"], 0.5)
        self.assertEqual(result["improved_n"], 1)
        self.assertEqual(result["worsened_n"], 1)

    def test_quadratic_weighted_kappa_is_one_for_exact_repeat(self):
        self.assertEqual(_quadratic_weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]), 1.0)

    def _result_tree(self, root: Path) -> None:
        rows = [
            {"env": {"dataset_index": index}}
            for index in range(200)
        ]
        payload = json.dumps({"single_results": rows})
        for model in EXPECTED_MODELS:
            for task in EXPECTED_TASKS:
                for difficulty in EXPECTED_DIFFICULTIES:
                    for condition in EXPECTED_CONDITIONS:
                        for history in EXPECTED_HISTORIES:
                            path = (
                                root
                                / model
                                / task
                                / difficulty
                                / condition
                                / history
                                / "cases_000_199"
                                / "results_final.json"
                            )
                            path.parent.mkdir(parents=True, exist_ok=True)
                            path.write_text(payload, encoding="utf-8")

    def test_sample_is_deterministic_paired_and_has_disjoint_reserve(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self._result_tree(root)
            first = build_sample_manifest(root, seed=17, sample_size=2, reserve_size=3)
            second = build_sample_manifest(root, seed=17, sample_size=2, reserve_size=3)
            self.assertEqual(first["selections"], second["selections"])
            self.assertEqual(first["selected_trajectories"], 256)
            for selection in first["selections"].values():
                self.assertEqual(len(selection["primary"]), 2)
                self.assertEqual(len(selection["reserve"]), 3)
                self.assertTrue(set(selection["primary"]).isdisjoint(selection["reserve"]))

    def test_memory_v2_sample_reads_manifests_and_selects_2560(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"env": {"dataset_index": index}} for index in range(200)]
            payload = json.dumps({"single_results": rows})
            counter = 0
            for variant, history in sorted(MEMORY_V2_ARMS):
                for raw_model in MEMORY_V2_MODEL_NAMES:
                    for difficulty in EXPECTED_DIFFICULTIES:
                        counter += 1
                        run_id = f"run-{counter}"
                        cells = []
                        for task in EXPECTED_TASKS:
                            cell = {
                                "task": task,
                                "difficulty": difficulty,
                                "condition": "raw" if variant != "oracle_anchor" else "vi",
                                "history_policy": history,
                                "dataset": {"indices": list(range(200))},
                            }
                            cells.append(cell)
                            result = (
                                root / variant / "results" / "v1" / run_id / "cells"
                                / task / difficulty / cell["condition"] / history
                                / "results_final.json"
                            )
                            result.parent.mkdir(parents=True, exist_ok=True)
                            result.write_text(payload, encoding="utf-8")
                        manifest = {
                            "run_id": run_id,
                            "bundle": {"model": raw_model},
                            "cells": cells,
                        }
                        manifest_path = root / variant / "manifests" / f"bundle-{counter:02d}.json"
                        manifest_path.parent.mkdir(parents=True, exist_ok=True)
                        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            sample = build_sample_manifest(
                root,
                seed=20260915,
                sample_size=20,
                reserve_size=20,
                design=MEMORY_V2_DESIGN,
            )
            self.assertEqual(sample["selected_trajectories"], 2560)
            self.assertEqual(sample["population_trajectories"], 25600)
            self.assertEqual(sample["population_cells"], 128)

    def test_corrected_memory_sample_keeps_four_arms_paired(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"env": {"dataset_index": index}} for index in range(200)]
            payload = json.dumps({"single_results": rows})
            counter = 0
            for variant, history in sorted(MEMORY_HISTORY_NEUTRAL_ARMS):
                for raw_model in MEMORY_V2_MODEL_NAMES:
                    for difficulty in EXPECTED_DIFFICULTIES:
                        counter += 1
                        run_id = f"run-{counter}"
                        cells = []
                        for task in EXPECTED_TASKS:
                            cell = {
                                "task": task, "difficulty": difficulty,
                                "condition": "raw", "history_policy": history,
                                "dataset": {"indices": list(range(200))},
                            }
                            cells.append(cell)
                            path = (root / variant / "results" / "v1" / run_id
                                    / "cells" / task / difficulty / "raw" / history
                                    / "results_final.json")
                            path.parent.mkdir(parents=True, exist_ok=True)
                            path.write_text(payload, encoding="utf-8")
                        manifest_path = root / variant / "manifests" / f"bundle-{counter:02d}.json"
                        manifest_path.parent.mkdir(parents=True, exist_ok=True)
                        manifest_path.write_text(json.dumps({
                            "run_id": run_id, "bundle": {"model": raw_model}, "cells": cells,
                        }), encoding="utf-8")
            sample = build_sample_manifest(
                root, seed=20260915, sample_size=20, reserve_size=20,
                design=MEMORY_HISTORY_NEUTRAL_DESIGN,
            )
            self.assertEqual(sample["population_cells"], 64)
            self.assertEqual(sample["population_trajectories"], 12800)
            self.assertEqual(sample["selected_trajectories"], 1280)


if __name__ == "__main__":
    unittest.main()
