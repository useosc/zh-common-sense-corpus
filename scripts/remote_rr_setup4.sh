#!/usr/bin/env bash
cd /root/autodl-tmp
PY=/root/miniconda3/bin/python
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
for u in "https://mirrors.aliyun.com/pypi/simple/" "https://pypi.tuna.tsinghua.edu.cn/simple/" "https://pypi.org/simple/"; do
  curl -s -o /dev/null -w "$u %{http_code}\n" --max-time 12 "$u"
done
$PY -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn \
  "transformers==4.38.2" sentencepiece scikit-learn scipy pyarrow 2>&1 | tail -6
$PY -c "import transformers; print('tf', transformers.__version__)" 2>&1 | tail -1
