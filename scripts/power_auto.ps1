# Switch back to balanced/adaptive power plan (for daytime).
Set-Location "D:\deepseek\zh-common-sense-corpus"
New-Item -ItemType Directory -Force -Path logs | Out-Null
powercfg /setactive SCHEME_BALANCED
Add-Content -Path logs\power.log -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') auto: $(powercfg /getactivescheme)"
Write-Host "power: balanced"
