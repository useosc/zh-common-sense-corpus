# 23 — 本地 1B 训练操作手册

> 适用：D:\deepseek\zh-common-sense-corpus，Windows + RTX 4050 6GB。
> 前置：bins 已下载（`data/processed/v4/train.bin`、`val.bin`），tokenizer v4 已就位。

## 1. 检查数据

```powershell
Get-ChildItem data\processed\v4 | Select-Object Name,Length
Get-Content data\processed\v4\meta.json
```

`meta.json` 里的 `tokenizer_sha256` 必须与 `tokenizer/artifacts/tokenizer.json` 一致，
否则训练脚本会拒绝启动。

## 2. 冒烟测试（5 分钟）

```powershell
python train\train.py --config configs\v4_1b_probe.toml
```

- 4 步、每步 8×512 tokens
- 首次会花约 90 秒编译
- 正常输出 `tok_per_s` 约 2,800–2,950

## 3. 正式训练（手动）

```powershell
python train\train.py --config configs\v4_1b_local.toml
```

- 0.84B 模型，bf16 + Lion + compile + 融合 RMSNorm + 梯度检查点
- batch 8，每步 4,096 tokens
- 每 1,000 步存 `checkpoints/v4_1b_local/last.pt`，并归档最近 3 个
- 日志：`checkpoints/v4_1b_local/metrics.jsonl`

## 4. 断点续训

```powershell
python train\train.py --config configs\v4_1b_local.toml --resume
```

按 Ctrl+C 中断也没关系，`last.pt` 每 1,000 步保存；重跑加 `--resume` 即可。

## 5. 夜间自动跑

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_nightly.ps1
```

- 计算到次日 07:00 的分钟数，传给 `--max-minutes`
- 到点自动保存并退出
- 用任务计划程序设为每天 22:00 触发即可

## 6. 观察指标

```powershell
Get-Content checkpoints\v4_1b_local\metrics.jsonl -Tail 20
```

关注 `loss` 是否下降、`tok_per_s` 是否稳定在 2,800+。`EVAL` 行是验证集 loss。

## 7. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `tokenizer mismatch` | bins 与 tokenizer 版本不一致，换对应的 tokenizer 或重新 tokenize |
| 首次 90 秒无输出 | torch.compile 在编译，正常 |
| `tok_per_s` 只有 300 | 用了 `grad_accum > 1`，改成 batch 放大 + accum 1 |
| 只有 80 tok/s | 权重是 fp32，确认 `weights_dtype = "bf16"` |
| CUDA OOM | 降 batch 到 6 或 seq 到 256 |
| 下载 SSL 超时 | 系统代理残留：`Set-ItemProperty "HKCU:\...\Internet Settings" -Name ProxyEnable -Value 0` |

## 8. 当前数据规模

- 已拼 `train.bin`：7 个分片，约 **281.8 亿 tokens（完整版已下载并拼好）**
- 完整 bins 仍在下载，下完替换 `train.bin` 后 `--resume` 继续即可


## 9. SFT 打包（2026-12-04 更新）

`train_sft.py` 已从「右侧 padding」改为「序列打包」：

- 多条对话样本首尾拼进固定长度 `max_len`，样本之间插 `<|endoftext|>` 作为分隔
- 每条样本的 **RoPE 位置从 0 重新计数**（`pos` 按段生成）
- attention 使用**块对角 mask**，样本之间互相不可见（避免交叉污染）
- 没有 padding（末尾不足部分用 eos 填充并被 mask 掉）
- assistant-only loss 不变

验证（`tests/test_packing.py`）：把样本 A、B 打进同一条序列后，A/B 位置的 logits 与
单独前向的差异 < 3e-7；去掉 mask 后 B 会被 A 污染（差异 5e-2）。

对预训练**无影响**：

- 预训练走的是 `attn_mask=None` 的旧路径，行为完全一致
- 正在运行的预训练进程使用已加载的代码，不受磁盘改动影响
- 模型结构、参数量、checkpoint 格式都没变

改动文件：`model/base.py`、`model/layers.py`、`model/dense.py`、`model/moe.py`、
`model/looped.py`（新增可选 `attn_mask`/二维 `pos`）、`sft/train_sft.py`（打包 collate）。
