Set-Location "D:\deepseek\zh-common-sense-corpus"
New-Item -ItemType Directory -Force -Path logs | Out-Null
python scripts\swan_mirror.py *>> logs\swan_mirror.log
