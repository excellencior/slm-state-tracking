"""The corrected memory rerun uses identical prompts across history policies."""
from pathlib import Path
import unittest

from setup.runner.h100_campaign import prepare


ROOT = Path(__file__).resolve().parents[2]


class HistoryNeutralCampaignTests(unittest.TestCase):
    def test_prompt_and_scope(self):
        config, entries = prepare(ROOT, ROOT / "setup/configs/h100_memory_history_neutral.yaml")
        self.assertEqual({e["variant"] for e in entries}, set(config["protocols"]))
        counts = {}
        for variant in config["protocols"]:
            manifests = [e["manifest"] for e in entries if e["variant"] == variant]
            counts[variant] = sum(len(c["dataset"]["indices"])
                                  for m in manifests for c in m["cells"])
            self.assertEqual(counts[variant], 3200)
            self.assertTrue(all(m["execution"]["trajectory_concurrency"] == 64
                                for m in manifests))
            for manifest in manifests:
                for prompt in manifest["prompt"]["instructions"].values():
                    self.assertNotIn("Earlier conversation turns are not provided", prompt)
                    self.assertNotIn("Your saved memory is the only information", prompt)
        self.assertEqual(sum(counts.values()), 12800)

        for schema in ("free", "fixed"):
            retained = next(e["manifest"] for e in entries
                            if e["variant"] == f"{schema}_history")
            memory_only = next(e["manifest"] for e in entries
                               if e["variant"] == f"{schema}_memory_only")
            self.assertEqual(retained["prompt"], memory_only["prompt"])
            self.assertEqual({c["history_policy"] for c in retained["cells"]}, {"retain"})
            self.assertEqual({c["history_policy"] for c in memory_only["cells"]},
                             {"memory_only"})


if __name__ == "__main__":
    unittest.main()
