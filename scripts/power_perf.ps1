# Switch to high-performance power plan (for overnight training).
Set-Location "D:\deepseek\zh-common-sense-corpus"
New-Item -ItemType Directory -Force -Path logs | Out-Null
powercfg /setactive SCHEME_MIN
Add-Content -Path logs\power.log -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') perf: $(powercfg /getactivescheme)"
Write-Host "power: high performance"
