# Nightly training: stop at a given hour (default 08:00), resume next time.
# Usage: right-click "Run with PowerShell", or
#   powershell -ExecutionPolicy Bypass -File scripts\run_nightly.ps1 -EndHour 8
param([int]$EndHour = 8)

$repo = "D:\deepseek\zh-common-sense-corpus"
$python = "python"
$config = "configs\local_4050_6g_lion.toml"

Set-Location $repo
New-Item -ItemType Directory -Force -Path logs | Out-Null

$now = Get-Date
$end = $now.Date.AddHours($EndHour)
if ($end -le $now) { $end = $end.AddDays(1) }
$minutes = [math]::Floor(($end - $now).TotalMinutes)
if ($minutes -lt 1) { $minutes = 1 }
Write-Host "start $(Get-Date -Format HH:mm), budget $minutes min, until $($end.ToString('HH:mm'))"

# Note: do NOT set $ErrorActionPreference = "Stop" here; python prints warnings to
# stderr and PowerShell would treat them as terminating errors.
& $python train/train.py --config $config --resume --max-minutes $minutes >> logs/nightly.log 2>&1
Write-Host "done $(Get-Date -Format HH:mm)"
