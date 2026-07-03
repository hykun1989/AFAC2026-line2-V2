# Experiment Monitoring

Updated: 2026-06-29

Remote server:

- Project directory: `/home/huangyk/AFAC2026`

Active monitor:

- PID file: `/home/huangyk/AFAC2026/logs/monitor/monitor_a1_a2_20260629.pid`
- Log file: `/home/huangyk/AFAC2026/logs/monitor/monitor_a1_a2_20260629.log`
- Launcher script: `/home/huangyk/AFAC2026/logs/monitor/start_monitor_a1_a2_20260629.sh`
- Interval: 60 seconds

The monitor records:

- A1 experiment processes.
- A2 experiment processes.
- A1 log file sizes and recent key result/error lines.
- A2 log file sizes and recent key result/error lines.

Watched A1 patterns:

- `test_lp_alpha_sweep`
- `test_self_train_v2`
- `test_stacking`
- `test_final_ensemble`

Watched A2 patterns:

- `eval_v19_calibrate`
- `test_kfold_student`
- `test_lgb_ranker`
- `test_ensemble_2stage`

Check monitor status:

```bash
cd /home/huangyk/AFAC2026
cat logs/monitor/monitor_a1_a2_20260629.pid
tail -120 logs/monitor/monitor_a1_a2_20260629.log
```

Stop monitor:

```bash
cd /home/huangyk/AFAC2026
kill "$(cat logs/monitor/monitor_a1_a2_20260629.pid)"
```

Do not stop experiment processes unless explicitly deciding to cancel an experiment.

## Local Pull Monitor

A local Windows-side monitor is available at:

- `scripts/monitor_remote_progress.py`

It periodically pulls remote status through `online_md/ssh_server.py` and writes local logs under:

- `logs/local_remote_monitor/`

Start it locally:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start_local_remote_monitor.ps1
```

Stop it locally:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/stop_local_remote_monitor.ps1
```

Run one snapshot without starting a loop:

```powershell
python scripts/monitor_remote_progress.py --once
```
