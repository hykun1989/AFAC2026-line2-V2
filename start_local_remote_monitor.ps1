$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$LogDir = Join-Path $Root "logs\local_remote_monitor"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$Stdout = Join-Path $LogDir "monitor_stdout.log"
$Stderr = Join-Path $LogDir "monitor_stderr.log"

$Args = @(
  "-u",
  "scripts\monitor_remote_progress.py",
  "--interval",
  "120"
)

$Process = Start-Process -FilePath "python" `
  -ArgumentList $Args `
  -WorkingDirectory $Root `
  -RedirectStandardOutput $Stdout `
  -RedirectStandardError $Stderr `
  -WindowStyle Hidden `
  -PassThru

Write-Host "Started local remote monitor PID=$($Process.Id)"
Write-Host "Log dir: $LogDir"
