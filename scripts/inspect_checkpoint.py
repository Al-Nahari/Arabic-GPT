#!/usr/bin/env python3
"""Inspect an Arabic GPT checkpoint without building the model.

Usage:
    python scripts/inspect_checkpoint.py
    python scripts/inspect_checkpoint.py models/model_final_main.pt --keys
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "models" / "model_final_main.pt"


def describe(value: object) -> str:
    if isinstance(value, torch.Tensor):
        return f"tensor {tuple(value.shape)} dtype={value.dtype}"
    if isinstance(value, dict):
        return f"dict ({len(value)} entries)"
    return f"{type(value).__name__} = {value!r}"[:300]


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect an Arabic GPT checkpoint")
    parser.add_argument("path", nargs="?", default=str(DEFAULT))
    parser.add_argument("--keys", action="store_true", help="print all state-dict keys")
    args = parser.parse_args()

    path = Path(args.path).expanduser()
    if not path.is_file():
        print(f"checkpoint not found: {path}")
        return 1

    try:
        obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception as exc:  # noqa: BLE001
        print(f"weights_only load failed ({type(exc).__name__}: {exc}); retrying")
        obj = torch.load(path, map_location="cpu", weights_only=False, mmap=True)

    print(f"file: {path} ({path.stat().st_size:,} bytes)")
    print(f"type: {type(obj).__name__}")

    if isinstance(obj, dict):
        print("top-level keys:", list(obj.keys()))
        for key, value in obj.items():
            if isinstance(value, dict):
                print(f"\n[{key}] {describe(value)}")
                for sub_key, sub_value in value.items():
                    print(f"  {sub_key}: {describe(sub_value)}")
            elif isinstance(value, torch.Tensor):
                print(f"[{key}] {describe(value)}")
            else:
                print(f"[{key}] {describe(value)}")

        state = obj.get("model") if isinstance(obj.get("model"), dict) else obj
        if isinstance(state, dict):
            tensors = sum(v.numel() for v in state.values() if isinstance(v, torch.Tensor))
            print(f"\nparameters: {tensors:,}")
            if args.keys:
                print("\nstate-dict keys:")
                for key in state:
                    print(" ", key)
    elif hasattr(obj, "__dict__"):
        print("attrs:", list(vars(obj).keys()))
    else:
        print("repr:", repr(obj)[:1000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
