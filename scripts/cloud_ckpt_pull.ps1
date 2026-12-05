Set-Location "D:\deepseek\zh-common-sense-corpus"
New-Item -ItemType Directory -Force -Path logs | Out-Null
python scripts\cloud_ckpt_pull_upload.py *>> logs\cloud_ckpt_pull.log
