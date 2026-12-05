Set-Location "D:\deepseek\zh-common-sense-corpus"
New-Item -ItemType Directory -Force -Path logs | Out-Null
python scripts\ckpt_sync.py --keep 2 *>> logs\ckpt_sync.log
