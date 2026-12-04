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
