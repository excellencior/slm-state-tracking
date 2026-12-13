"""Memory-responsibility H100 campaign contract."""
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "AQA-Bench"))

try:
    import openai  # noqa: F401
except ImportError:
    from setup.tests.test_state_and_judge import _install_vllm_wrapper_test_doubles
    _install_vllm_wrapper_test_doubles()

from aqa.models.vllm_model import VLLMModel
from experiment.runner import Experiment
from setup.runner.h100_campaign import prepare


class MemoryV2CampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config, cls.entries = prepare(ROOT, ROOT / "setup/configs/h100_memory_v2.yaml")

    def test_scope_and_parallelism(self):
        self.assertIn("no_history", Experiment.VALID_HISTORY_POLICIES)
        counts = {}
        for variant in self.config["protocols"]:
            cells = [c for e in self.entries if e["variant"] == variant for c in e["manifest"]["cells"]]
            counts[variant] = sum(len(c["dataset"]["indices"]) for c in cells)
        self.assertEqual(sum(counts.values()), 25600)
        self.assertEqual(counts["raw_anchor"], 6400)
        self.assertEqual(counts["oracle_anchor"], 6400)
        self.assertTrue(all(e["manifest"]["execution"]["trajectory_concurrency"] == 64
                            for e in self.entries))
        self.assertTrue(all(e["manifest"]["serving"]["max_num_seqs"] == 64
                            for e in self.entries))

    def test_arm_contracts(self):
        raw_entries = [e["manifest"] for e in self.entries if e["variant"] == "raw_anchor"]
        raw = raw_entries[0]
        oracle = next(e["manifest"] for e in self.entries if e["variant"] == "oracle_anchor")
        self.assertEqual({c["history_policy"] for m in raw_entries for c in m["cells"]},
                         {"retain", "no_history"})
        self.assertEqual({c["condition"] for c in raw["cells"]}, {"raw"})
        self.assertEqual(oracle["state_injection"],
                         {"include_dfs_stack": True, "include_bfs_queue": True})
        for entry in self.entries:
            if entry["variant"].startswith(("free_", "fixed_")):
                memory = entry["manifest"]["model_memory"]
                self.assertTrue(memory["constrained_json"])
                self.assertIn(memory["schema"], {"free", "fixed"})
                self.assertEqual(entry["manifest"]["execution"]["trajectory_concurrency"], 64)

    def test_fixed_prompt_prescribes_values_but_not_ground_truth(self):
        entry = next(e["manifest"] for e in self.entries if e["variant"] == "fixed_memory_only")
        for text in entry["prompt"]["instructions"].values():
            self.assertIn('"visited"', text)
            self.assertIn('"frontier"', text)
            self.assertIn("environment does not populate or correct", text)


class StructuredOutputTests(unittest.TestCase):
    def test_json_schema_and_history_omission(self):
        fake = patch("aqa.models.vllm_model.OpenAI").start()
        self.addCleanup(patch.stopall)
        response = types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(
                content='{"next_node":1,"memory":{}}'))], usage=None)
        fake.return_value.chat.completions.create.return_value = response
        tokenizer = types.SimpleNamespace(encode=lambda text, **kw: list(text))
        with patch("aqa.models.working_memory.memory_tokenizer", return_value=tokenizer):
            model = VLLMModel("fake", model_memory={"mode": "injection", "max_tokens": 1024,
                "schema": "free", "constrained_json": True, "tokenizer_path": "/unused"})
        self.addCleanup(model.close)
        model.reset("system")
        model("first")
        model("second", omit_history=True)
        call = fake.return_value.chat.completions.create.call_args
        self.assertEqual(call.kwargs["response_format"]["type"], "json_schema")
        self.assertEqual(len(call.kwargs["messages"]), 2)


if __name__ == "__main__":
    unittest.main()
