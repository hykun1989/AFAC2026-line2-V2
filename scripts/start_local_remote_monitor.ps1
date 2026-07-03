$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$LogDir = Join-Path $Root "logs\local_remote_monitor"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$Python = "python"
$Script = Join-Path $Root "scripts\monitor_remote_progress.py"
$Out = Join-Path $LogDir "monitor_stdout.log"
$Err = Join-Path $LogDir "monitor_stderr.log"

$Process = Start-Process `
  -FilePath $Python `
  -ArgumentList @($Script, "--interval", "120") `
  -WorkingDirectory $Root `
  -RedirectStandardOutput $Out `
  -RedirectStandardError $Err `
  -WindowStyle Hidden `
  -PassThru

$Process.Id | Set-Content -Encoding UTF8 (Join-Path $LogDir "launcher_process.pid")
Write-Output "Started local remote monitor. Launcher PID: $($Process.Id)"
Write-Output "Logs: $LogDir"
