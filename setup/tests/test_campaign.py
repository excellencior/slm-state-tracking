from __future__ import annotations

import math
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from setup.campaign import (
    DEFAULT_CONFIG,
    PROTOCOL_PATH,
    bundle_indices,
    expected_trajectories_per_model,
    load_campaign_config,
    _confirmatory,
    _extend_confirmatory,
)
from setup.manifest import load_yaml, materialize_manifest


class CampaignTests(unittest.TestCase):
    def test_small_run_config_is_valid(self):
        config = load_campaign_config(DEFAULT_CONFIG)
        protocol = load_yaml(PROTOCOL_PATH)
        self.assertIn(config["model"], protocol["models"])
        self.assertEqual(config["burnin_instances"], 17)
        self.assertEqual(config["confirmatory"]["prompt_profile"], "p1_concise_legacy")
        self.assertEqual(config["confirmatory"]["generation_profile"], "greedy_baseline")
        self.assertEqual(config["confirmatory"]["instances_per_cell"], 100)

    def test_model_name_resolves_its_four_internal_bundles(self):
        protocol = load_yaml(PROTOCOL_PATH)
        self.assertEqual(bundle_indices(protocol, "qwen35_4b"), [8, 9, 10, 11])

    def test_full_segment_count_covers_largest_bundle(self):
        protocol = load_yaml(PROTOCOL_PATH)
        largest_bundle = (
            len(protocol["tasks"])
            * len(protocol["conditions"])
            * max(item["instances"] for item in protocol["difficulties"].values())
        )
        segment_instances = 160
        segments = math.ceil(largest_bundle / segment_instances)
        self.assertGreaterEqual(segments * segment_instances, 1600)
        self.assertLess((segments - 1) * segment_instances, 1600)

    def test_one_model_has_6400_confirmatory_trajectories(self):
        protocol = load_yaml(PROTOCOL_PATH)
        self.assertEqual(expected_trajectories_per_model(protocol), 6400)

    def test_full_run_forwards_selected_profiles(self):
        config = load_campaign_config(DEFAULT_CONFIG)
        config["confirmatory"]["segment_instances"] = 160
        protocol = load_yaml(PROTOCOL_PATH)
        with patch("setup.campaign._helper") as helper:
            _confirmatory(config, protocol, Path(config["run_root"]), submit=False)
        command = helper.call_args.args[0]
        self.assertEqual(
            command[command.index("--prompt-profile") + 1],
            config["confirmatory"]["prompt_profile"],
        )
        self.assertEqual(
            command[command.index("--generation-profile") + 1],
            config["confirmatory"]["generation_profile"],
        )
        self.assertEqual(
            command[command.index("--selection-instances") + 1],
            "100",
        )

    def test_extension_verifies_completed_source_and_forwards_disjoint_slice(self):
        config = load_campaign_config(DEFAULT_CONFIG)
        protocol = load_yaml(PROTOCOL_PATH)
        with tempfile.TemporaryDirectory() as directory:
            run_root = Path(directory)
            source_root = run_root / "confirmatory/qwen35_4b"
            (source_root / "manifests").mkdir(parents=True)
            for bundle_index in bundle_indices(protocol, "qwen35_4b"):
                manifest = materialize_manifest(
                    project_root=Path(__file__).resolve().parents[2],
                    protocol_path=PROTOCOL_PATH,
                    split_path=Path(__file__).resolve().parents[1]
                    / "configs/splits/traversal_v1.json",
                    bundle_index=bundle_index,
                    prompt_profile=config["confirmatory"]["prompt_profile"],
                    generation_profile=config["confirmatory"]["generation_profile"],
                    selection_instances=100,
                )
                (source_root / "manifests" / f"bundle-{bundle_index:02d}.json").write_text(
                    json.dumps(manifest), encoding="utf-8"
                )
                complete = source_root / "results/v1" / manifest["run_id"] / "complete.json"
                complete.parent.mkdir(parents=True)
                complete.write_text(json.dumps({"state": "complete"}), encoding="utf-8")
            with patch("setup.campaign._helper") as helper:
                _extend_confirmatory(
                    config,
                    protocol,
                    run_root,
                    "qwen35_4b",
                    100,
                    200,
                    submit=False,
                )
        command = helper.call_args.args[0]
        self.assertEqual(command[command.index("--selection-start") + 1], "100")
        self.assertEqual(command[command.index("--selection-instances") + 1], "100")
        self.assertTrue(
            any(
                "confirmatory_extensions/qwen35_4b/from_100_to_200" in item
                for item in command
            )
        )


if __name__ == "__main__":
    unittest.main()
