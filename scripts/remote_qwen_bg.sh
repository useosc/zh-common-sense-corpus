#!/usr/bin/env bash
cd /root/autodl-tmp
PY=/root/miniconda3/envs/cs/bin/python
cat > /root/autodl-tmp/run_qwen_all.sh <<'EOF'
#!/usr/bin/env bash
cd /root/autodl-tmp
PY=/root/miniconda3/envs/cs/bin/python
export HF_ENDPOINT=https://hf-mirror.com
$PY - <<'PY'
from huggingface_hub import snapshot_download
p = snapshot_download('Qwen/Qwen3-Reranker-0.6B', local_dir='/root/autodl-tmp/qwen3rr',
                      allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model'])
print('model ok', p)
PY
$PY /root/autodl-tmp/qwen3rr_eval.py --n 3000 --batch 8
EOF
sed -i 's/\r$//' /root/autodl-tmp/run_qwen_all.sh /root/autodl-tmp/qwen3rr_eval.py
nohup bash /root/autodl-tmp/run_qwen_all.sh > /root/autodl-tmp/qwen_all.log 2>&1 &
echo started $!
