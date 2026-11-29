#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
F=2020-40_zh_head_0000.jsonl
for host in "https://hf-mirror.com/datasets/Skywork/SkyPile-150B/resolve/main/data" "https://huggingface.co/datasets/Skywork/SkyPile-150B/resolve/main/data"; do
  echo "== $host"
  curl -sL --max-time 30 -r 0-100000000 -o /dev/null -w "%{http_code} %{size_download} %{speed_download}\n" "$host/$F"
done
