#!/usr/bin/env bash
source /etc/network_turbo >/dev/null 2>&1 || true
cd /root/autodl-tmp
if [ ! -d zh-common-sense-corpus/.git ]; then
  git clone --depth 1 https://github.com/useosc/zh-common-sense-corpus.git
fi
cd zh-common-sense-corpus
git pull -q
mkdir -p logs classifier tokenizer/artifacts data/sources data/processed
(
  /root/miniconda3/bin/conda create -y -n cs python=3.11
  /root/miniconda3/envs/cs/bin/pip install -q -r requirements.txt
  /root/miniconda3/envs/cs/bin/pip install -q torch==2.5.1
) > logs/setup.log 2>&1 &
echo setup_started
