"""Windows launcher for the local scheduler, without a console window.

Started at logon by the "AI Trend Monitor" scheduled task (see install_task.ps1).
Sends one newsletter immediately, then every 30 minutes in testing mode
(weekly in production). Logs are appended to data/scheduler.log.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)

log_path = ROOT / "data" / "scheduler.log"
log_path.parent.mkdir(exist_ok=True)
log_file = open(log_path, "a", buffering=1, encoding="utf-8")  # noqa: SIM115
sys.stdout = sys.stderr = log_file

from app.scheduler import main  # noqa: E402

raise SystemExit(main(["--run-now"]))
