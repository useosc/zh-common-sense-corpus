# Download SkyPile shards for the common-sense corpus v2.
# Aborts stalled transfers quickly (speed-limit) and retries.
param([int]$Start = 15, [int]$End = 63)
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$dir = "data/sources/skypile"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$log = "logs/download.log"
function Say($m) { $l = "$(Get-Date -Format 'HH:mm:ss') $m"; Write-Host $l; Add-Content $log $l -Encoding UTF8 }

for ($i = $Start; $i -le $End; $i++) {
    $name = "zh_{0:d4}.jsonl" -f $i
    $out = Join-Path $dir $name
    if ((Test-Path $out) -and (Get-Item $out).Length -gt 500MB) { continue }
    Remove-Item $out -ErrorAction SilentlyContinue
    $url = "https://hf-mirror.com/datasets/Skywork/SkyPile-150B/resolve/main/data/2020-40_zh_head_{0:d4}.jsonl" -f $i
    $ok = $false
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        Say "download $name (attempt $attempt)"
        curl.exe -sL --connect-timeout 15 --speed-limit 200000 --speed-time 30 --max-time 600 -o $out $url
        if ((Test-Path $out) -and (Get-Item $out).Length -gt 500MB) {
            Say ("ok $name {0:N0} MB" -f ((Get-Item $out).Length / 1MB))
            $ok = $true
            break
        }
        Remove-Item $out -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 3
    }
    if (-not $ok) { Say "FAILED $name" }
}
Say "DOWNLOAD_DONE"
