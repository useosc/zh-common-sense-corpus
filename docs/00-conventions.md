# 00 — 协作规范（每次任务都会用到）

> 这份文档记录账号、密钥、机器、日志、定时任务的固定做法。新会话先读这里。

## 1. 密钥与存放

所有 token 只放**本地 `.env`（已 gitignore）**，绝不提交、绝不写进脚本：

```
AUTODL_TOKEN=...        # AutoDL 控制台 → 设置 → 开发者 Token
HF_TOKEN=...            # HuggingFace（用户 hellorobot）
SWANLAB_API_KEY=...     # SwanLab（用户 hellorobot）
```

云上实例的 `/root/autodl-tmp/.env` 是同一份，脚本用 `set -a; . /root/autodl-tmp/.env` 读取。

## 2. GitHub

- 代码账号：**useosc**（`992383472@qq.com`）
- HTTPS 到 github.com 经常不通，**统一用 SSH + 仓库 deploy key**：
  - `zh-common-sense-corpus` → `~/.ssh/id_corpus`
  - `tiny-bilingual-lm` → `~/.ssh/id_ed25519`（旧的 dsh-deploy-key）
- 每个仓库 `git config core.sshCommand "ssh -i ... -o BatchMode=yes"`
- 提交信息用英文短句，一条提交一件事；每次任务结束前 `git push origin main`
- 推送被 GitHub secret scanning 拦截时：删掉敏感字符串（不要 force push 带密钥的历史）

## 3. HuggingFace

- 上传用 `hellorobot` 命名空间；数据集 `hellorobot/zh-common-sense-corpus`，模型 `hellorobot/zh-common-sense-100m-v2`（v3 另建）
- 本机 `huggingface.co` 不可达，**下载走 `hf-mirror.com`**；上传只能在云上（`source /etc/network_turbo`）
- 数据卡放 `docs/HF_DATASET_CARD.md`，上传脚本会自动把它作为 README

## 4. AutoDL

- API host：`https://api.autodl.com`；鉴权 `Authorization: <token>`
- 常用接口：
  - `POST /api/v1/dev/wallet/balance`（json={}）
  - `POST /api/v1/dev/instance/pro/create`（gpu_spec_uuid / expand_system_disk_by_gb / image_uuid / start_command）
  - `GET  /api/v1/dev/instance/pro/status?instance_uuid=`
  - `GET  /api/v1/dev/instance/pro/snapshot?instance_uuid=` → ssh_command / root_password
  - `POST /api/v1/dev/instance/pro/power_off`、`/release`
- 辅助脚本（本仓库 `scripts/`）：`adl_create_v3.py`、`adl_wait.py`、`adl_ssh.py`、`adl_run.py`、`adl_put.py`、`adl_get.py`、`adl_release.py`
- **区域差异很大**：北京区 HF 直连 ~15MB/s，西部区 ~1.2MB/s；下载慢就换区
- 磁盘：`expand_system_disk_by_gb` 按需扩（226GB 盘可用 ~200GB）
- **训练完只 `power_off`，不 `release`**：保留数据/环境做 SFT、RL、视觉实验；关机只收存储费
- pip 不要走学术代理：`unset http_proxy...` 后用阿里云镜像

## 5. SwanLab

- 项目：`zh-common-sense`，用户 `hellorobot`，地址 `https://swanlab.cn/@hellorobot/zh-common-sense`
- 两种接入：
  1. 训练脚本内置：`train/swan.py` 的 `Swan` 类（设了 `SWANLAB_API_KEY` 就自动上报）
  2. 已启动的任务用旁路：`scripts/swanlab_sidecar.py` 尾随 `metrics.jsonl`
- 上报字段：`train/loss`、`train/lr`、`train/tok_per_s`、`val/loss`、`val/ppl`

## 6. 定时任务与目标

- 每个长任务：`schedule_create` 每 3 小时一次，prompt 写“读 PROGRESS/PLAN，继续推进，不要等用户”
- 状态写 `PROGRESS.md`（追加式，带时间戳），计划写 `PLAN.md`（勾选式）
- 完成或用户改需求时删旧 schedule，避免重复打扰
- goal 被暂停后模型无法自行 resume，需要用户一句话恢复；平时依赖 schedule + 会话继续

## 7. 成本规则

- 数据阶段用便宜卡（4080S/3090 级），训练阶段再换强卡；同区同机避免搬数据
- 每 1–2 小时看一次余额；训练完立刻 power off
- 当前 4080S 约 ¥1.6/h，226GB 盘存储费另计

## 8. 数据规范

- **唯一化存储**：每篇文档只存一份，带 `bucket` 标签（T0/T1/T2/T3/U/F2/F1）
- 频率权重只在训练采样器里体现（`train/data_weighted.py`），不再物理复制
- 来源字段 `source` 必须保留（skypile/fineweb2/wikipedia/synth）
- 原始语料过滤后立即删除，只留 parquet；`data/sources/manifest_v3.json` 记录可重下清单

## 9. 仓库结构约定

```
data/scripts/   下载、过滤、去重、组料、打包
train/          trainer + 加权采样 + swan
eval/           探针/弃答/BPB
docs/           00 本文件、01 数据卡、02 弃答、03 AutoDL、08 结果
scripts/        云端与本地运维脚本
demo/           本地对比网页
```
