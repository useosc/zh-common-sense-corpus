$ErrorActionPreference = "Stop"
$repo = "D:\deepseek\zh-common-sense-corpus"
Set-Location $repo
if (-not (Test-Path logs)) { New-Item -ItemType Directory logs | Out-Null }
$py = (Get-Command python).Source
Start-Process -FilePath $py -ArgumentList "-u", "demo\playground\app.py" `
  -WorkingDirectory $repo -RedirectStandardOutput "logs\playground.out" `
  -RedirectStandardError "logs\playground.err" -WindowStyle Hidden
Start-Sleep -Seconds 5
Start-Process "http://127.0.0.1:7865"
Write-Host "playground started: http://127.0.0.1:7865"
