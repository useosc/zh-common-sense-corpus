#!/usr/bin/env bash
cd /root/autodl-tmp/zh-common-sense-corpus
pkill -f 'full_[d]river' 2>/dev/null || true
pkill -f 'full_[d]ownload' 2>/dev/null || true
pkill -f 'remote_[w]atchdog' 2>/dev/null || true
sleep 2
sed -i 's|scripts/full_download.py --start $start --end $end --workers 24|scripts/full_download_aria.py --start $start --end $end --workers 6|' scripts/full_driver.sh
grep -n 'full_download' scripts/full_driver.sh
rm -f data/sources/wave/*.part
nohup bash scripts/remote_watchdog.sh > logs/nohup_watchdog.log 2>&1 &
sleep 1
nohup bash scripts/full_driver.sh 120 483 >> logs/nohup_full.log 2>&1 &
echo "driver restarted"

# reranker deps for base python (torch 2.0 already there)
/root/miniconda3/bin/pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple \
  --trusted-host pypi.tuna.tsinghua.edu.cn "transformers==4.38.2" sentencepiece scikit-learn scipy 2>&1 | tail -2
/root/miniconda3/bin/python -c "import torch, transformers; print('rr env', torch.__version__, transformers.__version__, torch.cuda.is_available())"
nohup /root/miniconda3/bin/python /root/autodl-tmp/reranker_train.py > /root/autodl-tmp/rr_train.log 2>&1 &
echo "rr started $!"
sleep 10
tail -3 /root/autodl-tmp/rr_train.log
