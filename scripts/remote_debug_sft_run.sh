#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
/root/miniconda3/envs/cs/bin/python scripts/remote_debug_sft.py 2>&1 | tail -12
