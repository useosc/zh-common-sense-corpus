#!/usr/bin/env bash
nproc; free -g | head -2; df -h / | tail -1
source /etc/network_turbo >/dev/null 2>&1 || true
F=2020-40_zh_head_0000.jsonl
for host in "https://hf-mirror.com/datasets/Skywork/SkyPile-150B/resolve/main/data" "https://huggingface.co/datasets/Skywork/SkyPile-150B/resolve/main/data"; do
  echo "== $host"
  curl -sL --max-time 25 -r 0-80000000 -o /dev/null -w "%{http_code} %{size_download} %{speed_download}\n" "$host/$F"
done
echo "== modelscope"
curl -sL --max-time 25 -r 0-80000000 -o /dev/null -w "%{http_code} %{size_download} %{speed_download}\n" "https://modelscope.cn/models/Qwen/Qwen2.5-7B-Instruct/resolve/master/config.json"
