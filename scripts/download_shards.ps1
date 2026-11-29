# Download SkyPile shards for the common-sense corpus v2.
param([int]$Start = 5, [int]$End = 63)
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
    $url = "https://hf-mirror.com/datasets/Skywork/SkyPile-150B/resolve/main/data/2020-40_zh_head_{0:d4}.jsonl" -f $i
    Say "download $name"
    curl.exe -sL --retry 4 --retry-delay 3 --max-time 2400 -o $out $url
    if ((Test-Path $out) -and (Get-Item $out).Length -gt 500MB) {
        Say ("ok $name {0:N0} MB" -f ((Get-Item $out).Length / 1MB))
    } else {
        Say "FAILED $name"
        Remove-Item $out -ErrorAction SilentlyContinue
    }
}
Say "DOWNLOAD_DONE"
