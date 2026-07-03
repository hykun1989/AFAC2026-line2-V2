$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$LogDir = Join-Path $Root "logs\local_remote_monitor"
$PidFile = Join-Path $LogDir "launcher_process.pid"

if (Test-Path -LiteralPath $PidFile) {
  $PidText = Get-Content -Raw -LiteralPath $PidFile
  $MonitorPid = [int]$PidText.Trim()
  $Proc = Get-Process -Id $MonitorPid -ErrorAction SilentlyContinue
  if ($Proc) {
    Stop-Process -Id $MonitorPid -Force
    Write-Output "Stopped local remote monitor PID $MonitorPid"
  } else {
    Write-Output "No running process found for PID $MonitorPid"
  }
} else {
  Write-Output "No launcher PID file found at $PidFile"
}

$InternalPidFile = Join-Path $LogDir "monitor_remote_progress.pid"
if (Test-Path -LiteralPath $InternalPidFile) {
  Remove-Item -LiteralPath $InternalPidFile -Force
}
