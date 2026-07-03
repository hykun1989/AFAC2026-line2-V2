from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import os
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SSH_HELPER = ROOT / "online_md" / "ssh_server.py"
LOCAL_LOG_DIR = ROOT / "logs" / "local_remote_monitor"
PID_FILE = LOCAL_LOG_DIR / "monitor_remote_progress.pid"


REMOTE_CMD = r"""cd /home/huangyk/AFAC2026 && \
echo "===== REMOTE $(date '+%F %T') =====" && \
echo "--- processes ---" && \
ps -o pid,stat,etime,pcpu,pmem,rss,cmd -u huangyk | \
grep -E 'a1_online_aligned_eval|a2_fusion_search_v21_bucket|test_lp_alpha_sweep|test_self_train_v2|test_stacking|test_final_ensemble|test_final_ensemble_noleak|eval_v19_calibrate|test_kfold_student|test_lgb_ranker|test_ensemble_2stage|monitor_a1_a2' | \
grep -v grep || true && \
echo "--- current A1/A2 tails ---" && \
tail -60 logs/a1_parallel/a1_online_aligned_eval_20260630.log 2>/dev/null || true && \
tail -60 logs/a2_parallel/fusion_search_v21_bucket_gpu7_20260630.log 2>/dev/null || true && \
echo "--- current result files ---" && \
ls -lh logs/a1_parallel/a1_online_aligned_eval_20260630.json logs/a2_parallel/fusion_search_v21_bucket_20260630.json 2>/dev/null || true && \
echo "--- a1 key logs ---" && \
for f in logs/a1_parallel/*.log; do \
  [ -f "$f" ] || continue; \
  printf '[%s bytes] %s\n' "$(stat -c '%s' "$f" 2>/dev/null || echo 0)" "$f"; \
  grep -E 'NOLEAK|BEST|FINAL|Best|best=|Alpha|Fold|Round|Traceback|ERROR|out of memory' "$f" | tail -10 || true; \
done && \
echo "--- a2 key logs ---" && \
for f in logs/a2_parallel/*cpu*.log logs/a2_parallel/*.log; do \
  [ -f "$f" ] || continue; \
  printf '[%s bytes] %s\n' "$(stat -c '%s' "$f" 2>/dev/null || echo 0)" "$f"; \
  grep -E 'NDCG|Best|best|Delta|V19|V7|Rule|Student|Single|Ensemble|LightGBM|Fold|Traceback|ERROR|out of memory' "$f" | tail -10 || true; \
done && \
echo "--- remote monitor tail ---" && \
tail -80 logs/monitor/monitor_a1_a2_20260629.log 2>/dev/null || true"""


def _load_ssh_helper():
    spec = importlib.util.spec_from_file_location("ssh_server", SSH_HELPER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load SSH helper: {SSH_HELPER}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(text: str, *, also_stdout: bool) -> None:
    LOCAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOCAL_LOG_DIR / f"remote_progress_{dt.date.today():%Y%m%d}.log"
    with log_path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(text)
        if not text.endswith("\n"):
            f.write("\n")
    if also_stdout:
        print(text, end="" if text.endswith("\n") else "\n")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _check_existing() -> None:
    if not PID_FILE.exists():
        return
    try:
        old_pid = int(PID_FILE.read_text(encoding="utf-8").strip())
    except ValueError:
        return
    if old_pid != os.getpid() and _pid_alive(old_pid):
        raise SystemExit(f"Monitor already appears to be running with PID {old_pid}.")


def fetch_once(also_stdout: bool = False) -> None:
    ssh_helper = _load_ssh_helper()
    stamp = dt.datetime.now().strftime("%F %T")
    header = f"\n\n===== LOCAL {stamp} =====\n"
    try:
        out, err = ssh_helper.run_command(REMOTE_CMD)
    except Exception as exc:  # noqa: BLE001 - monitor should keep running.
        out, err = "", f"{type(exc).__name__}: {exc}"
    body = header
    if out:
        body += out
        if not out.endswith("\n"):
            body += "\n"
    if err:
        body += "--- ssh stderr ---\n" + err
        if not err.endswith("\n"):
            body += "\n"
    _write(body, also_stdout=also_stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pull remote A1/A2 experiment progress periodically.")
    parser.add_argument("--interval", type=int, default=120, help="Polling interval in seconds.")
    parser.add_argument("--once", action="store_true", help="Fetch one snapshot and exit.")
    parser.add_argument("--stdout", action="store_true", help="Also print snapshots to stdout.")
    args = parser.parse_args()

    LOCAL_LOG_DIR.mkdir(parents=True, exist_ok=True)
    if not args.once:
        _check_existing()
        PID_FILE.write_text(str(os.getpid()), encoding="utf-8")

    try:
        fetch_once(also_stdout=args.stdout or args.once)
        while not args.once:
            time.sleep(max(10, args.interval))
            fetch_once(also_stdout=args.stdout)
    finally:
        if not args.once:
            try:
                if PID_FILE.read_text(encoding="utf-8").strip() == str(os.getpid()):
                    PID_FILE.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    main()
