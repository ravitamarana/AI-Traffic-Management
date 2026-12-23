"""Standalone background worker for running the four-camera AI video pipeline.

Can be deployed as a Render Background Worker (paid tier) or invoked manually.
If `WORKER_INTERVAL_SECONDS` > 0, repeats the pipeline on that schedule;
otherwise runs once and exits cleanly.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def run_once() -> int:
    print(f"[worker] Starting main.py from {BASE_DIR}", flush=True)
    proc = subprocess.run([sys.executable, str(BASE_DIR / "main.py")], cwd=BASE_DIR)
    print(f"[worker] Completed with exit code {proc.returncode}", flush=True)
    return proc.returncode


def main() -> None:
    interval = int(os.getenv("WORKER_INTERVAL_SECONDS", "0"))
    if interval <= 0:
        sys.exit(run_once())

    while True:
        run_once()
        print(f"[worker] Sleeping {interval}s before next cycle...", flush=True)
        time.sleep(interval)


if __name__ == "__main__":
    main()
