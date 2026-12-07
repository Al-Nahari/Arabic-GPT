"""Lightweight repository checks that do not require torch or Flask."""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_SHA = "b6bba6319000c96c9c4d177ecc724473fadae481955873dd2f8095d8645eb9bb"


class RepositorySmokeTest(unittest.TestCase):
    def test_core_files_exist(self) -> None:
        for rel in (
            "README.md",
            "LICENSE",
            "requirements.txt",
            "start.bat",
            "app/app.py",
            "app/engine.py",
            "app/model.py",
            "app/static/index.html",
            "training/pipeline.py",
            "training/config.json",
            "artifacts/RUN_SUMMARY.json",
            "models/tokenizer.json",
        ):
            self.assertTrue((ROOT / rel).is_file(), rel)

    def test_tokenizer_hash(self) -> None:
        digest = hashlib.sha256((ROOT / "models" / "tokenizer.json").read_bytes()).hexdigest()
        self.assertEqual(digest, TOKENIZER_SHA)

    def test_config_matches_summary(self) -> None:
        cfg = json.loads((ROOT / "training" / "config.json").read_text(encoding="utf-8"))
        summary = json.loads((ROOT / "artifacts" / "RUN_SUMMARY.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["model"]["n_layer"], 6)
        self.assertEqual(cfg["model"]["n_embd"], 512)
        self.assertEqual(cfg["model"]["block_size"], 1024)
        self.assertEqual(summary["params"], 34_479_360)
        self.assertEqual(summary["train_tokens"], 499_908_608)

    def test_weights_are_not_tracked(self) -> None:
        gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("*.pt", gitignore)
        self.assertIn("*.safetensors", gitignore)
        self.assertIn("!models/tokenizer.json", gitignore)


if __name__ == "__main__":
    unittest.main()
