from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from setup.scripts.prefetch_models import merge_provenance


class PrefetchModelTests(unittest.TestCase):
    def test_selected_model_does_not_erase_existing_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            model_root = Path(directory)
            output = model_root / "MODEL_PROVENANCE.json"
            existing = {
                "models": {
                    "qwen35_4b": {
                        "repo_id": "Qwen/Qwen3.5-4B",
                        "revision": "4" * 40,
                        "local_dir": "/models/qwen35_4b",
                    }
                }
            }
            output.write_text(json.dumps(existing), encoding="utf-8")

            payload = merge_provenance(
                output,
                model_root,
                {
                    "qwen35_2b": {
                        "repo_id": "Qwen/Qwen3.5-2B",
                        "revision": "2" * 40,
                        "local_dir": "/models/qwen35_2b",
                    }
                },
            )

            self.assertEqual(set(payload["models"]), {"qwen35_2b", "qwen35_4b"})
            self.assertEqual(
                payload["models"]["qwen35_4b"]["local_dir"], "/models/qwen35_4b"
            )

    def test_selected_model_refreshes_its_existing_record(self):
        with tempfile.TemporaryDirectory() as directory:
            model_root = Path(directory)
            output = model_root / "MODEL_PROVENANCE.json"
            output.write_text(
                json.dumps({"models": {"qwen35_4b": {"revision": "old"}}}),
                encoding="utf-8",
            )
            refreshed = {
                "repo_id": "Qwen/Qwen3.5-4B",
                "revision": "new",
                "local_dir": "/models/qwen35_4b",
            }

            payload = merge_provenance(
                output, model_root, {"qwen35_4b": refreshed}
            )

            self.assertEqual(payload["models"]["qwen35_4b"], refreshed)


if __name__ == "__main__":
    unittest.main()
