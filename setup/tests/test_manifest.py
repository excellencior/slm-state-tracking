from __future__ import annotations

import tempfile
import unittest
import json
import sys
import types
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path

import yaml

from setup.manifest import (
    ManifestError,
    expand_bundles,
    load_yaml,
    materialize_manifest,
    write_or_validate_manifest,
)
from setup.runner.serve import vllm_args, vllm_environment
from setup.runner.run_matrix import _configure_console_logging


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs/experiments/slm_long_horizon_vi_v1.yaml"
SPLIT = ROOT / "configs/splits/traversal_v1.json"
PROJECT = ROOT.parent


@contextmanager
def pinned_protocol():
    protocol = load_yaml(PROTOCOL)
    protocol["prompt_file"] = str((PROTOCOL.parent / protocol["prompt_file"]).resolve())
    protocol["prompt_profiles"] = {
        name: str((PROTOCOL.parent / path).resolve())
        for name, path in protocol["prompt_profiles"].items()
    }
    for profile in protocol["model_profiles"].values():
        profile["revision"] = "a" * 40
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "protocol.yaml"
        path.write_text(yaml.safe_dump(protocol, sort_keys=False), encoding="utf-8")
        yield path


class ManifestTests(unittest.TestCase):
    def test_console_logging_separates_progress_and_errors(self):
        calls = []

        class FakeLogger:
            def remove(self):
                calls.append(("remove",))

            def add(self, sink, **kwargs):
                calls.append(("add", sink, kwargs))

        fake_module = types.SimpleNamespace(logger=FakeLogger())
        with patch.dict(sys.modules, {"loguru": fake_module}):
            _configure_console_logging()

        self.assertEqual(calls[0], ("remove",))
        self.assertIs(calls[1][1], sys.stdout)
        self.assertIs(calls[2][1], sys.stderr)
        progress_filter = calls[1][2]["filter"]
        self.assertTrue(progress_filter({"level": types.SimpleNamespace(no=20)}))
        self.assertFalse(progress_filter({"level": types.SimpleNamespace(no=40)}))

    def test_confirmatory_grid_has_sixteen_bundles(self):
        protocol = load_yaml(PROTOCOL)
        self.assertEqual(len(expand_bundles(protocol)), 16)
        self.assertEqual(protocol["execution"]["trajectory_concurrency"], 16)
        self.assertEqual(protocol["serving"]["gpu_memory_utilization"], 0.95)
        for generation in protocol["generation_profiles"].values():
            self.assertEqual(generation["max_new_tokens"], 4096)
            self.assertEqual(generation["thinking_token_budget"], 2048)
            self.assertEqual(generation["save_period"], 16)

    def test_normal_and_hard_counts_are_fixed(self):
        with pinned_protocol() as protocol:
            normal = materialize_manifest(
                project_root=PROJECT, protocol_path=protocol, split_path=SPLIT, bundle_index=0
            )
            hard = materialize_manifest(
                project_root=PROJECT, protocol_path=protocol, split_path=SPLIT, bundle_index=2
            )
        self.assertEqual(len(normal["cells"]), 8)
        self.assertTrue(all(len(cell["dataset"]["indices"]) == 200 for cell in normal["cells"]))
        self.assertTrue(all(len(cell["dataset"]["indices"]) == 200 for cell in hard["cells"]))
        self.assertTrue(all(cell["dataset"]["dataset_size"] == 800 for cell in normal["cells"]))
        self.assertTrue(all(cell["dataset"]["dataset_size"] == 1500 for cell in hard["cells"]))

    def test_smoke_manifest_is_distinct_and_small(self):
        with pinned_protocol() as protocol:
            manifest = materialize_manifest(
                project_root=PROJECT,
                protocol_path=protocol,
                split_path=SPLIT,
                bundle_index=0,
                smoke_instances=2,
            )
        self.assertEqual(manifest["execution_mode"], "smoke")
        self.assertTrue(all(len(cell["dataset"]["indices"]) == 2 for cell in manifest["cells"]))

    def test_smoke_and_calibration_indices_are_nested(self):
        with pinned_protocol() as protocol:
            smoke = materialize_manifest(
                project_root=PROJECT,
                protocol_path=protocol,
                split_path=SPLIT,
                bundle_index=0,
                smoke_instances=2,
            )
            calibration = materialize_manifest(
                project_root=PROJECT,
                protocol_path=protocol,
                split_path=SPLIT,
                bundle_index=0,
                smoke_instances=25,
                execution_mode="calibration",
                conditions_override=["raw"],
            )
            confirmatory = materialize_manifest(
                project_root=PROJECT,
                protocol_path=protocol,
                split_path=SPLIT,
                bundle_index=0,
            )
        for task in ("bfs", "dfs"):
            smoke_indices = next(cell for cell in smoke["cells"] if cell["task"] == task)["dataset"]["indices"]
            calibration_indices = next(
                cell for cell in calibration["cells"] if cell["task"] == task
            )["dataset"]["indices"]
            confirmatory_indices = next(
                cell for cell in confirmatory["cells"] if cell["task"] == task
            )["dataset"]["indices"]
            self.assertLessEqual(set(smoke_indices), set(calibration_indices))
            self.assertLessEqual(set(calibration_indices), set(confirmatory_indices))

    def test_extension_slice_is_disjoint_and_completes_target(self):
        with pinned_protocol() as protocol:
            first = materialize_manifest(
                project_root=PROJECT,
                protocol_path=protocol,
                split_path=SPLIT,
                bundle_index=0,
                selection_instances=100,
            )
            extension = materialize_manifest(
                project_root=PROJECT,
                protocol_path=protocol,
                split_path=SPLIT,
                bundle_index=0,
                selection_start=100,
                selection_instances=100,
            )
            target = materialize_manifest(
                project_root=PROJECT,
                protocol_path=protocol,
                split_path=SPLIT,
                bundle_index=0,
                selection_instances=200,
            )
        for old_cell, new_cell, target_cell in zip(
            first["cells"], extension["cells"], target["cells"]
        ):
            old = set(old_cell["dataset"]["indices"])
            new = set(new_cell["dataset"]["indices"])
            expected = set(target_cell["dataset"]["indices"])
            self.assertFalse(old & new)
            self.assertEqual(old | new, expected)

    def test_existing_manifest_rejects_changed_content(self):
        with pinned_protocol() as protocol:
            manifest = materialize_manifest(
                project_root=PROJECT, protocol_path=protocol, split_path=SPLIT, bundle_index=0
            )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            write_or_validate_manifest(path, manifest)
            write_or_validate_manifest(path, dict(manifest))
            changed = dict(manifest)
            changed["bundle_index"] = 3
            with self.assertRaises(ManifestError):
                write_or_validate_manifest(path, changed)

    def test_serving_command_is_single_gpu_and_enables_prefix_caching(self):
        with pinned_protocol() as protocol:
            manifest = materialize_manifest(
                project_root=PROJECT, protocol_path=protocol, split_path=SPLIT, bundle_index=12
            )
        with patch.dict("os.environ", {}, clear=True):
            command = vllm_args(manifest, PROJECT, port=18001)
        self.assertEqual(command[1:3], ["-m", "vllm.entrypoints.openai.api_server"])
        self.assertEqual(command[3], "--model")
        self.assertEqual(command[4], manifest["model"]["repo_id"])
        self.assertIn("--tensor-parallel-size", command)
        self.assertEqual(command[command.index("--tensor-parallel-size") + 1], "1")
        self.assertIn("--enable-prefix-caching", command)
        self.assertEqual(
            command[command.index("--served-model-name") + 1], "google/gemma-4-e4b-it"
        )

    def test_thinking_budget_forces_compatible_vllm_runner(self):
        with pinned_protocol() as protocol:
            manifest = materialize_manifest(
                project_root=PROJECT, protocol_path=protocol, split_path=SPLIT, bundle_index=0
            )
        self.assertEqual(vllm_environment(manifest), {"VLLM_USE_V2_MODEL_RUNNER": "0"})
        manifest["generation"]["thinking_token_budget"] = None
        self.assertEqual(vllm_environment(manifest), {})

    def test_unpinned_model_cannot_materialize(self):
        with pinned_protocol() as protocol:
            unpinned = load_yaml(protocol)
            unpinned["model_profiles"]["qwen3_17b"]["revision"] = None
            protocol.write_text(yaml.safe_dump(unpinned, sort_keys=False), encoding="utf-8")
            with self.assertRaisesRegex(ManifestError, "no pinned revision"):
                materialize_manifest(
                    project_root=PROJECT,
                    protocol_path=protocol,
                    split_path=SPLIT,
                    bundle_index=0,
                )

    def test_calibration_overrides_are_recorded_and_raw_only(self):
        with pinned_protocol() as protocol:
            manifest = materialize_manifest(
                project_root=PROJECT,
                protocol_path=protocol,
                split_path=SPLIT,
                bundle_index=0,
                smoke_instances=5,
                execution_mode="calibration",
                prompt_profile="p1_concise_legacy",
                generation_profile="temperature_0_6",
                conditions_override=["raw"],
            )
        self.assertEqual(manifest["execution_mode"], "calibration")
        self.assertEqual(manifest["prompt"]["prompt_id"], "p1_concise_legacy")
        self.assertEqual(manifest["generation_profile"], "temperature_0_6")
        self.assertEqual(len(manifest["cells"]), 2)
        self.assertTrue(all(cell["condition"] == "raw" for cell in manifest["cells"]))

    def test_local_snapshot_revision_must_match_manifest(self):
        with pinned_protocol() as protocol:
            manifest = materialize_manifest(
                project_root=PROJECT, protocol_path=protocol, split_path=SPLIT, bundle_index=0
            )
        with tempfile.TemporaryDirectory() as directory:
            model_root = Path(directory)
            snapshot = model_root / "snapshot"
            snapshot.mkdir()
            provenance = {
                "models": {
                    "qwen3_17b": {
                        "repo_id": "Qwen/Qwen3-1.7B",
                        "revision": "b" * 40,
                        "local_dir": str(snapshot),
                    }
                }
            }
            (model_root / "MODEL_PROVENANCE.json").write_text(
                json.dumps(provenance), encoding="utf-8"
            )
            with patch.dict("os.environ", {"LHM_MODEL_ROOT": str(model_root)}, clear=True):
                with self.assertRaisesRegex(RuntimeError, "does not match manifest revision"):
                    vllm_args(manifest, PROJECT, port=18001)
                provenance["models"]["qwen3_17b"]["revision"] = "a" * 40
                (model_root / "MODEL_PROVENANCE.json").write_text(
                    json.dumps(provenance), encoding="utf-8"
                )
                command = vllm_args(manifest, PROJECT, port=18001)
            self.assertIn(str(snapshot), command)
            self.assertEqual(
                command[command.index("--served-model-name") + 1], "Qwen/Qwen3-1.7B"
            )

    def test_qwen35_uses_triton_gdn_prefill_to_avoid_flashinfer_jit(self):
        with pinned_protocol() as protocol:
            manifest = materialize_manifest(
                project_root=PROJECT, protocol_path=protocol, split_path=SPLIT, bundle_index=8
            )
        with patch.dict("os.environ", {}, clear=True):
            command = vllm_args(manifest, PROJECT, port=18001)
        self.assertEqual(
            command[command.index("--gdn-prefill-backend") + 1], "triton"
        )
