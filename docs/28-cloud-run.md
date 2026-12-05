# 28 — 云端 4090D 训练记录（2026-12-05）

## 实例

| 项 | 值 |
|---|---|
| 平台 | AutoDL |
| GPU | RTX 4090D 24GB |
| 系统盘 | 60GB 扩展（总 89GB，够用即可） |
| 实例 | pro-796460262b21 |
| 预算 | 充 ¥50，设置 `--max-minutes 700`（约 11.7h，费用约 ¥23–27） |

## 数据

为省磁盘和下载时间，只下 **前 6 个分片（12.9GB，64.4 亿 tokens）**：

- 镜像 hf-mirror，6 线程，边下边拼成 `train.bin`，删分片
- 总下载约 **50 分钟**（镜像总带宽约 8–20MB/s）
- `val.bin` 0.56GB，`meta.json` 由脚本写入（tokenizer sha 一致）

## 训练配置（`configs/v4_1b_cloud.toml`）

| 参数 | 值 | 原因 |
|---|---|---|
| batch | 8 | 24GB 够用，无梯度检查点 |
| grad_checkpoint | false | torch 2.0 下 compile + checkpoint 触发 FakeTensor bug |
| compile | true | 4090D 上 MFU 约 50% |
| fused_rms | false | torch 2.0 没有 `F.rms_norm` |
| sdpa_flash | false | torch 2.0 的 flash 反向只支持 sm80，4090D 是 sm89 |
| skip_grad_norm | 5000 | 随机初始化时 grad_norm ~1000，阈值 500 会全跳过 |

## 实测

| 项 | 值 |
|---|---|
| 速度 | **16,500 tok/s** |
| MFU | **约 50%** |
| 显存 | 11.7GB / 24GB |
| 每步 | 0.25s（4,096 tokens） |

对比本地 4050：2,650 tok/s → **约 6.2×**。

## 检查点策略

- 本地：保留最新 2 个 archive，更早的由 `scripts/ckpt_sync.py` 上传到 HF
  `hellorobot/zh-common-sense-1b-checkpoints`，成功后删除本地
- Windows 计划任务 `zh-ckpt-sync` 每小时跑一次
- 云端：archive 保留 3 个（3.2GB×3），磁盘足够；结束后用 sftp 拉回 best.pt
