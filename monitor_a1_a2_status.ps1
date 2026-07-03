param(
    [int]$IntervalSeconds = 300,
    [int]$Iterations = 0
)

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$OutDir = Join-Path $Root "logs\local_remote_monitor"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$RemoteCommand = @'
cd /home/huangyk/AFAC2026
echo "===== $(date '+%F %T') ====="
echo "--- processes ---"
ps -eo pid,ppid,stat,pcpu,pmem,etime,cmd | grep '/home/huangyk/AFAC2026' | grep -E 'a1_|a2_' | grep -v grep || true
echo "--- gpu7 ---"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader | tail -1
echo "--- a1 anchor-safe log tail ---"
tail -20 logs/a1_parallel/a1_anchor_safe_sign_meta_gpu7_20260630.log 2>/dev/null || true
echo "--- a1 anchor-safe json summary ---"
python3 - <<'PY'
import json, pathlib
p=pathlib.Path('logs/a1_parallel/a1_anchor_safe_sign_meta_gpu7_20260630.json')
print('exists', p.exists(), 'size', p.stat().st_size if p.exists() else 0)
if p.exists() and p.stat().st_size:
    d=json.loads(p.read_text())
    print(json.dumps(d.get('summary', d), ensure_ascii=False)[:3000])
PY
echo "--- a2 v22b summary ---"
python3 - <<'PY'
import json, pathlib
p=pathlib.Path('logs/a2_parallel/a2_covis_v22b_fixed_grid_20260630.json')
print('exists', p.exists(), 'size', p.stat().st_size if p.exists() else 0)
if p.exists() and p.stat().st_size:
    d=json.loads(p.read_text())
    s=d.get('summary', d)
    keep={k:s.get(k) for k in ['status','mean_delta','wins','best_fixed_config','best_low_churn_fixed_config']}
    print(json.dumps(keep, ensure_ascii=False)[:3000])
PY
'@

$i = 0
while ($true) {
    $i += 1
    $Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $Log = Join-Path $OutDir "remote_status_$Stamp.log"
    python (Join-Path $Root "online_md\ssh_server.py") $RemoteCommand | Tee-Object -FilePath $Log
    if ($Iterations -gt 0 -and $i -ge $Iterations) {
        break
    }
    Start-Sleep -Seconds $IntervalSeconds
}
