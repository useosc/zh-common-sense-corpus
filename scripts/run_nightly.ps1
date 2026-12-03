# 夜间训练：22:00 启动，最晚 07:00 停止；下次自动 resume
# 用法：在仓库根目录右键“使用 PowerShell 运行”，或用任务计划程序调用
$ErrorActionPreference = "Stop"
$repo = "D:\deepseek\zh-common-sense-corpus"
$python = "python"
$config = "configs\v4_1b_local.toml"

Set-Location $repo
New-Item -ItemType Directory -Force -Path logs | Out-Null

$now = Get-Date
$end = $now.Date.AddHours(7)
if ($end -le $now) { $end = $end.AddDays(1) }
$minutes = [math]::Floor(($end - $now).TotalMinutes)
if ($minutes -lt 1) { $minutes = 1 }
Write-Host "start $(Get-Date -Format HH:mm), budget $minutes min, until $($end.ToString('HH:mm'))"

& $python train/train.py --config $config --resume --max-minutes $minutes *>> logs/nightly.log
Write-Host "done $(Get-Date -Format HH:mm)"
