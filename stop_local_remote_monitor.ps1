$ErrorActionPreference = "SilentlyContinue"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$PidFile = Join-Path $Root "logs\local_remote_monitor\monitor_remote_progress.pid"

if (Test-Path $PidFile) {
  $MonitorPid = [int](Get-Content -Raw -LiteralPath $PidFile)
  $Proc = Get-Process -Id $MonitorPid -ErrorAction SilentlyContinue
  if ($Proc) {
    Stop-Process -Id $MonitorPid
    Write-Host "Stopped local remote monitor PID=$MonitorPid"
  } else {
    Write-Host "No running monitor process for PID=$MonitorPid"
  }
  Remove-Item -LiteralPath $PidFile -Force
} else {
  Write-Host "No monitor PID file found."
}
