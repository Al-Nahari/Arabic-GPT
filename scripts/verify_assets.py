#!/usr/bin/env python3
"""Verify the model assets and tokenizer fingerprints.

Usage:
    python scripts/verify_assets.py
    python scripts/verify_assets.py --weights
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXPECTED = {
    "tokenizer.json": {
        "sha256": "b6bba6319000c96c9c4d177ecc724473fadae481955873dd2f8095d8645eb9bb",
        "bytes": 3_135_555,
        "required": True,
    },
    "model_final_main.pt": {
        "sha256": "5bfa392ee60b5ff5db8986b40ee6ae63583c53a4b00f03edbff97f2570da6102",
        "bytes": 137_943_469,
        "required": False,
    },
    "model.safetensors": {
        "sha256": "16af7cf2732efb889c1b73ecf4b7d218e6158fa1ebb950b7563d9a3948df94fd",
        "bytes": 137_922_104,
        "required": False,
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check(name: str, spec: dict, required: bool) -> bool:
    path = ROOT / "models" / name
    if not path.is_file():
        level = "FAIL" if required else "SKIP"
        print(f"[{level}] {name}: not found at {path}")
        return not required
    size = path.stat().st_size
    digest = sha256_file(path)
    size_ok = size == spec["bytes"]
    hash_ok = digest == spec["sha256"]
    status = "OK  " if (size_ok and hash_ok) else "FAIL"
    print(f"[{status}] {name}")
    print(f"        size   {size:,} bytes" + ("" if size_ok else f" (expected {spec['bytes']:,})"))
    print(f"        sha256 {digest}")
    if not hash_ok:
        print(f"        expected {spec['sha256']}")
    return size_ok and hash_ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Arabic GPT assets")
    parser.add_argument("--weights", action="store_true", help="also verify the large weight files")
    args = parser.parse_args()

    ok = check("tokenizer.json", EXPECTED["tokenizer.json"], required=True)
    if args.weights:
        ok = check("model_final_main.pt", EXPECTED["model_final_main.pt"], required=True) and ok
        ok = check("model.safetensors", EXPECTED["model.safetensors"], required=False) and ok
    else:
        print("[SKIP] model_final_main.pt (use --weights to verify)")
        print("[SKIP] model.safetensors (use --weights to verify)")

    print("\nResult:", "all checked assets match" if ok else "mismatch or missing required asset")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
