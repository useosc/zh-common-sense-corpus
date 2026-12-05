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

## 训练配置（`configs/cloud_4090d_24g.toml`）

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


## SwanLab 指标上报（2026-12-05）

云端 Python 3.8 + 旧版 swanlab（0.4.x）调用新 API 返回 422，新版 swanlab 不支持 py3.8。
解决：在云端建 py3.10 环境，只装 swanlab（不装 torch）：

`ash
conda create -y -n swan python=3.10
/root/miniconda3/envs/swan/bin/pip install swanlab
nohup env SWANLAB_API_KEY=... /root/miniconda3/envs/swan/bin/python -u swan_logger.py &
`

swan_logger.py 每 45 秒读云端 metrics.jsonl 的新行，上报到 SwanLab：
- run 名：4-1b-cloud-4090d
- config 里包含：batch_size、grad_accum、seq_len、lr、optimizer、compile、grad_checkpoint、gpu

## 性能调参（bs16）

| 配置 | tok/s | MFU | 显存 |
|---|---|---|---|
| bs8 | 16,500 | 50% | 11.9GB |
| **bs16** | **19,000** | **58%** | 20.1GB |

bs24 预计超过 24GB 会 OOM，暂不尝试。


## 配置文件按硬件拆分（2026-12-05）

以后换卡不用改一个巨型配置，按「平台_显卡_显存」命名：

| 文件 | 适用 | 优化器 | batch | 说明 |
|---|---|---|---|---|
| `configs/local_4050_6g.toml` | RTX 4050 6GB | Lion | 4 | 显存小，必须梯度检查点 |
| `configs/cloud_4090d_24g.toml` | RTX 4090D 24GB | **AdamW fp32** | 12 | 显存够，选更稳的 AdamW |

### 为什么云端用 AdamW、本地用 Lion

AdamW fp32 需要 `exp_avg + exp_avg_sq` 两份状态：843M × 4B × 2 = **6.74GB**，
比 Lion 的 1.69GB 多 **5.05GB**。

- 4090D 24GB：权重 1.69 + 梯度 1.69 + AdamW 6.74 = 10.1GB，激活还能留 ~13.9GB
  → bs 12 稳定（bs14 太紧，容易 OOM）
- 4050 6GB：同样配置直接爆显存，只能 Lion + bs4 + 梯度检查点

速度上 Lion 更快（本地 2,620 vs AdamW8bit 1,506 tok/s），但云端显存充足，
AdamW 更稳、每 token 收敛通常更好，符合“线上稳定优先”的目标。


## 切到 AdamW（2026-12-05 下午）

### 过程

1. 本地 `last.pt`（step 75,440 / 1.545 亿 tokens）上传云端，耗时约 30 分钟（上行 ~1MB/s）
2. 第一次启动失败：旧 checkpoint 是 Lion，AdamW 加载其状态报 `KeyError: step`
   → 加异常保护 + `opt.state.clear()`
3. bs12 + AdamW fp32 OOM（24GB 上限，logits 一项就 384MB）
4. 改 bs8，成功：

| 项 | 值 |
|---|---|
| 起点 | step 75,440（tokens 154,501,120） |
| 数据 | 完整 28,183,728,094 tokens（56.37GB） |
| batch | 8（4,096 tokens/步） |
| 速度 | **约 10,000 tok/s** |
| MFU | 约 31% |
| 显存 | 20.5GB / 24GB |
| 优化器 | AdamW fp32（状态从零开始） |

AdamW 比 Lion 慢（19k → 10k tok/s），但更稳；显存换 batch 的账：
AdamW 状态 6.74GB + 权重/梯度 3.4GB + 激活 ~10GB，bs12 会超，bs8 刚好。

### 元数据

checkpoint 现在带 `tokens_seen`、`optimizer_type`、`data_meta`；每个 run 写 `run_meta.json`。


## 环境升级：py3.11 + torch 2.5（2026-12-05 14:00）

旧镜像 py3.8 + torch2.0 限制太多，已在实例内建新 conda 环境：

| 项 | 旧 | 新 |
|---|---|---|
| Python | 3.8 | **3.11.18** |
| torch | 2.0.0+cu118 | **2.5.1+cu124** |
| F.rms_norm | 无 | 可用（`fused_rms = true`） |
| flash attention（sm89） | 不可用 | 可用（`sdpa_flash = true`） |
| SwanLab | 只能外部镜像 | 训练进程直接上报 |

torch 通过阿里云 pypi 镜像安装（download.pytorch.org 不可达），约 15 分钟。

### 效果

| 配置 | tok/s | MFU |
|---|---|---|
| 旧环境 bs8 | 10,250 | 31% |
| **新环境 bs10** | **约 17,700** | **54%** |

显存 reserved 24.4GB，比较满，后续若要 bs12 需再评估。
