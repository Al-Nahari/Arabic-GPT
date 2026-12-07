"""Copy the newest training checkpoint and small status files to Google Drive.

Runs forever (until PIPELINE_DONE) and is safe to kill at any time. Training keeps
writing checkpoints atomically, so a copy only starts after latest.json points at a
fully written file.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

WORK = Path(os.environ.get("WORK", "/content/arabic_gpt_work"))
RUN = os.environ.get("RUN_NAME", "main")
DRIVE_ROOT = Path(os.environ.get("DRIVE_ROOT", "/content/drive/MyDrive/Arabic_GPT_Runs"))
LIVE = DRIVE_ROOT / f"{RUN}_live"
LOG = Path("/content/logs/backup_daemon.log")
INTERVAL = int(os.environ.get("BACKUP_INTERVAL", "45"))
CKPT_DIR = WORK / "checkpoints" / RUN


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def main() -> None:
    LIVE.mkdir(parents=True, exist_ok=True)
    log(f"backup daemon start pid={os.getpid()} work={WORK} run={RUN} live={LIVE}")
    last_step = None
    last_metrics = None
    last_state = None
    while True:
        try:
            if not (WORK / "pipeline_state.json").exists():
                time.sleep(INTERVAL)
                continue
            state_raw = (WORK / "pipeline_state.json").read_text(encoding="utf-8")
            state = json.loads(state_raw)
            latest_p = CKPT_DIR / "latest.json"
            if latest_p.exists():
                latest = json.loads(latest_p.read_text(encoding="utf-8"))
                step = int(latest.get("step", 0))
                ckpt = CKPT_DIR / latest["file"]
                if step != last_step and ckpt.exists():
                    t0 = time.time()
                    copy_atomic(ckpt, LIVE / "ckpt_latest.pt")
                    copy_atomic(latest_p, LIVE / "latest.json")
                    last_step = step
                    log(f"checkpoint step={step:,} copied ({ckpt.stat().st_size/1024**2:.0f} MiB) "
                        f"in {time.time()-t0:.0f}s")
            metrics = WORK / "reports" / f"metrics_{RUN}.jsonl"
            if metrics.exists():
                sz = metrics.stat().st_size
                if sz != last_metrics:
                    copy_atomic(metrics, LIVE / f"metrics_{RUN}.jsonl")
                    last_metrics = sz
            if state_raw != last_state:
                copy_atomic(WORK / "pipeline_state.json", LIVE / "pipeline_state.json")
                for name in ("DATA_CARD.md", "manifest.json", "test_eval.json", "generation.json",
                             f"metrics_{RUN}.jsonl"):
                    p = WORK / "reports" / name
                    if p.exists():
                        copy_atomic(p, LIVE / p.name)
                cfgp = WORK / "config.json"
                if cfgp.exists():
                    copy_atomic(cfgp, LIVE / "config.json")
                last_state = state_raw
            status = {
                "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "step": last_step,
                "pipeline_done": bool(state.get("pipeline_done")),
                "stages": sorted(k[:-5] for k in state if k.endswith("_done")),
            }
            (LIVE / "BACKUP_STATUS.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
            if state.get("pipeline_done"):
                log("PIPELINE_DONE seen; backup daemon exiting")
                break
        except Exception as e:
            log(f"backup error: {type(e).__name__}: {str(e)[:300]}")
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
