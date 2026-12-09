# 19 — 全量清洗流水线 Runbook（冻结版）

> 目标：把中文网页清洗成可训练的 parquet。**除非出现故障，不再修改本流程。**
> 最后更新：2026-12-03

## 1. 架构（四段并行）

```
① 下载  hf_hub_download，32 文件并发，镜像 hf-mirror.com
        → data/sources/wave/*.jsonl
② 过滤  char n-gram Ridge（80k 标签），12 worker（匹配 12 核配额）
        规则预筛：长度 80–4000、CJK≥0.5
        ridge ≥ 1.5 保留（约 43% 文档）
        → data/processed/full/part__*.parquet（text/source/ridge/p_core）
③ 重排  bge-reranker-base 微调版（80k），GPU batch 64
        对 ② 的 part 重新打分，写 rerank 列
        → data/processed/reranked/part__*.parquet
④ 上传  每有新的 part 就推 HF
        → hellorobot/zh-common-sense-corpus-clean（② 的产物）
        reranker 模型 → hellorobot/zh-common-sense-filter-reranker
        ngram 模型   → hellorobot/zh-common-sense-logs
⑤ tokenizer  全部完成后用 1.5 亿字符训练，vocab 32768
```

## 2. 当前配置（不要改）

| 项 | 值 |
|---|---|
| 目标文件数 | 240（约 290GB raw，约 65–70GB parquet） |
| 波大小 | 40 文件 |
| 下载并发 | 32 |
| 过滤 worker | 12（cgroup 配额 12 核，`cpu.max 1200000/100000`） |
| BLAS 线程 | OMP/OPENBLAS/MKL = 1 |
| 保留阈值 | ridge ≥ 1.5 |
| 上传 | 后台 `upload_dataset_resumable.py`，断点续传 |

## 3. 关键脚本

| 脚本 | 作用 |
|---|---|
| `scripts/run_full_v3.sh` | 主循环：下载→过滤→删原始，最后 tokenizer |
| `scripts/watch_v3.sh` | 每 2 分钟检查，driver 死了自动重启 |
| `scripts/hf_download_wave.py` | 下载，跳过已过滤文件 |
| `data/scripts/filter_full.py` | 过滤，多进程 |
| `data/scripts/rerank_parts.py` | GPU 重排，持续消费新 part |
| `scripts/remote_start_rerank.sh` | 等模型就绪→启动重排→上传模型 |
| `scripts/remote_upload_clean.sh` | 上传清洗数据 |

## 4. 启动与恢复

```bash
# 启动主流水线
bash scripts/remote_restart_v3.sh
# 启动重排（等模型就绪）
bash scripts/remote_start_rerank.sh
# 上传清洗数据
bash scripts/remote_upload_clean.sh
```

事故恢复顺序：

1. `adl_list_instances.py` 确认实例
2. SSH 检查 `data/processed/full` 的 part 数
3. 若 driver 死了：`bash scripts/remote_restart_v3.sh`
4. 若实例被释放：新开 500GB 盘实例，跑 `scripts/remote_new_setup.sh`，上传 classifier/manifest，再启动
5. 数据可从 HF 恢复，不必重跑

## 5. 监控

- 每 30 分钟定时巡检：part 数、wave 大小、driver 存活、上传是否在跑、磁盘
- 云端 watchdog 每 2 分钟自愈
- 磁盘 >85% 告警

## 6. 已知限制（写下来避免重复踩坑）

- AutoDL `nproc` 不可信，必须看 `/sys/fs/cgroup/cpu.max`；本实例只有 12 核
- HF 直连不稳定，`hf_hub_download` + 镜像比 aria2 稳
- 上传/下载会互相抢带宽
- 释放实例必须显式传 UUID，绝不能依赖 `instance_id.txt`
- 过滤速度上限：12 核 × 约 360 docs/s ≈ 4300 docs/s

## 7. 规模换算

| raw | 过滤后 parquet | tokens（估） |
|---|---|---|
| 100GB | 约 18GB | 约 4B |
| 290GB（当前目标） | 约 52GB | 约 10B |
| 700GB | 约 126GB | 约 25B |

时间/费用（12 核 + 13MB/s）：700GB 约 45 小时、¥70；290GB 约 14 小时、¥25。

## 8. 长度规则的来源与修正（2026-12-03）

**80 字下限**：沿用 v3 清洗规则，本意是去掉标题、导航、单句短讯。它不是从数据分布
推导的，属于经验值。实测（3 万条样本）文档长度 p1=223、p5=281，低于 150 字的极少；
150–300 字区间 core 率只有 9.5%，确实偏低，所以 80 的下限风险很小。

**4000 字上限**：原本是为评分/存储截断设的，但代码写成了“超过 4000 直接丢弃”。
这是错的——按老师分统计：

| 长度 | n | core 率 | 有效(≥2)率 |
|---|---|---|---|
| 150–300 | 2,069 | 9.5% | 46.2% |
| 300–600 | 8,002 | 13.9% | 45.2% |
| 600–1000 | 7,216 | 14.6% | 45.7% |
| 1000–2000 | 7,570 | 14.5% | 45.5% |
| 2000–4000 | 3,312 | 16.4% | 51.9% |
| **>4000** | **1,448** | **22.9%** | **64.9%** |

长文质量最高，丢弃等于扔掉最好的 5%。已修正为：**保留 >4000 的文档，存储时截断到
4000 字**，评分仍看前 600 字。此修改从下一波开始生效，不重启当前进程。

## 9. 去重：暂缓，记入未来计划（2026-12-03）

决定：**当前这批数据不做去重**，直接使用。理由：

- 网页部分已过滤到约 200 篇/文件的量级，且来源是 SkyPile/FineWeb-2，官方已做过基础去重
- 教材数据量小（K12 + MiniCorpus 约 4.3GB 文本），人工/抽检可接受
- 去重会引入“误删教学重复”的风险，收益小于成本

未来要补时，按以下方案（已调研）：

| 层次 | 方法 | 适用 |
|---|---|---|
| 精确 | 文本归一化 + blake2b 全局 set | 所有数据，最便宜 |
| 近似 | 5-gram shingle + MinHash 128 + LSH 16×8，Jaccard≥0.8 | 网页主体 |
| 段落级 | 段落切分 + 哈希/MinHash 0.9，只删跨书重复 | 教材专用 |
| 跨源 | 教材优先，网页中命中教材的整篇删除 | 教材 vs 网页 |

参考：FineWeb（MinHash, 5-gram, 0.8）、DCLM、Llama 3（文档级 MinHash + 行级去重）。

规模提示：

- 400 万篇：单机 MinHash 约 2–3GB 内存、几小时
- 4 亿篇：需要分片 + 按 band 键 shuffle（datatrope 方案），单机不可行

待办：写 `data/scripts/dedup_parts.py`，在下一批数据前接入。

## 12. 代码提交规范（强制）

**每次改代码/配置/文档，必须立刻提交并推送到 GitHub，不留在工作区。**

```powershell
cd D:\deepseek\zh-common-sense-corpus
git add -A
git -c user.name=useosc -c user.email=992383472@qq.com commit -m "<type>: <一句话说明>"
git push origin main
```

约定：

| 项 | 规则 |
|---|---|
| 提交时机 | 每个可工作的改动完成后立即提交；大改可分多次 |
| type | `train` / `data` / `demo` / `docs` / `study` / `fix` / `chore` |
| 说明 | 写清“做了什么 + 关键数字”，例如 `train: block buffer, 2620 tok/s` |
| 推送 | 每次都 push 到 `origin main`，不在本地堆积 |
| 兜底 | Windows 计划任务 `zh-corpus-autocommit` 每 30 分钟自动 commit+push |
| 不提交 | `.env`、`logs/`、`checkpoints/`、`data/processed/`、大文件（已在 .gitignore） |

自动提交脚本：`scripts/autocommit.ps1`；日志 `logs/autocommit.log`。

训练/服务运行中也可以提交（不影响进程），只是不要提交正在写入的大文件。

## 13. 电源模式（已按用户要求移除）

2026-12-04 曾加入 22:00 高性能 / 07:00 平衡的自动切换，用户随后要求取消：

- 计划任务 `zh-power-perf`、`zh-power-auto` 已删除
- `scripts/power_perf.ps1`、`scripts/power_auto.ps1` 已删除
- `run_nightly.ps1` 不再切换电源方案
- 当前保持系统「平衡」方案，亮度保持最低（0）

需要时可以手动 `powercfg /setactive SCHEME_MIN`，或按 Fn+Q 切联想厂商模式。


## 14. 云端资产流程（2026-12-05 定）

正确顺序：**先把数据/权重放到 HF，再租机器，实例从网络下载。**

```
本地/上一台实例  --上传-->  HuggingFace  --下载-->  新实例
（不在本地和实例之间直接传大文件）
```

原因：本地到云端上行只有约 1MB/s，3.2GB 的 checkpoint 传了 30 分钟；
HF 作为中转，实例下载 / 云端上传都更可控。

### 具体约定

1. 语料 bins、tokenizer：提前传到 HF dataset（已有 `zh-common-sense-corpus-v4-tokens`）
2. checkpoint：云端训练时由 `scripts/ckpt_sync.py` 定期上传到
   `hellorobot/zh-common-sense-1b-checkpoints`，本地只保留最新 2 个
3. 新实例开机后：
   - 从 HF（hf-mirror）下载所需分片（Range 续传 + 校验大小）
   - 从 HF 下载 last.pt 续训
   - 不再从本地 sftp 上传大文件
4. 本地脚本只负责编排（SSH 执行命令），不搬运数据

### 实测补充：云端直连 HF 会被墙

- AutoDL 实例访问 `huggingface.co` 报 `Network is unreachable`
- 下载可以用 `hf-mirror.com`（读），但上传不行
- 所以要备份云端 checkpoint 时：
  1. 从实例 sftp 拉回本地（国内链路，通常 5–10MB/s）
  2. 本地再异步上传 HF
- 云端 checkpoints 关闭优化器状态（`save_optimizer = false`），单个文件约 1.7GB 而不是 9.5GB



## 15. 云端磁盘预算（2026-12-05 教训）

AutoDL 实例总盘约 89GB，**租机器前必须先算账**：

| 项 | 大小 |
|---|---|
| 完整 bins（train 56.37GB + val 0.56GB） | 57GB |
| conda 环境 ×2（torch + swanlab） | 约 6GB |
| checkpoint（last + best，不含优化器） | 6.5GB |
| archive（保留 1–2 个） | 3.4GB |
| 余量 | **约 15GB** |

### 硬性规则

1. checkpoint 不存优化器状态（`save_optimizer = false`）：9.5GB → 3.2GB
2. archive 保留不超过 2 个
3. 训练脚本保存时先看剩余空间；<10GB 不再写 archive，<4GB 跳过保存并告警
4. 外部 guard（`disk_guard.py`，每 5 分钟）：剩余 <10GB 删最旧 archive，<6GB 删到只剩 1 个
5. 每次 save 会先写 `.tmp`，**峰值是 2 倍文件大小**；必须预留 3.5GB 以上
6. 出现 `*.tmp` 残留要立即删


## 16. 云端 checkpoint 上传：改用 ModelScope（2026-12-05）

AutoDL 实例访问 `huggingface.co` 被墙，HF 上传不可用；ModelScope 国内直连、速度约 **14MB/s**。

- 仓库：`hellorobot/zh-common-sense-1b-checkpoints`（dataset）
- 云端脚本：`ms_sync.py`，每 15 分钟检查 `best.pt` / `last.pt` 是否变化，变了就上传
- token 存在实例 `.env` 的 `MODELSCOPE_API_TOKEN`，不写进代码
- 临时文件 `/root/autodl-tmp/ms_sync_state.json` 记录已上传版本

本地不再做 HF 中转（原来的 `zh-cloud-ckpt` 任务已删除）。


## 17. 检查点策略（2026-12-05 调整）

保存和归档分开，均可配置：

| 配置 | 含义 | 云端 | 本地 |
|---|---|---|---|
| `save_interval` | 写 `last.pt` 的频率（可恢复点） | 1,000 步 | 1,000 步 |
| `archive_interval` | 生成 `archive/step_XXXXXX.pt` 的频率 | **10,000 步** | 500 步 |
| `archive_keep` | 本地保留 archive 个数 | 3 | 10 |
| `best_save_interval` | best.pt 最小重写间隔 | 2,000 步 | 2,000 步 |

### 远程备份

- **ModelScope**：`hellorobot/zh-common-sense-1b-checkpoints`
- 只上传 **带 step 号的 archive**（`archive/step_085000.pt` …），外加一个 `best.pt`
- 云端每 15 分钟扫描一次，新文件才传（state 文件记录已传清单）
- 这样远程能区分不同 step，而不是只覆盖 best/last

### 本地

- 本地按 `save_interval` 存 last、按 `archive_interval` 存快照，最多留 10 个
- 本地不再上传（避免慢上行浪费时间），云端负责归档


## 18. 阶段产物上传规范（2026-12-09）

每个训练阶段结束都必须上传产物，避免“白训”：

| 阶段 | 上传仓库 | 文件 |
|---|---|---|
| 预训练 | `zh-common-sense-1b-checkpoints` | `pretrain_best_XXXXXX_fp32.pt`（续训用）+ `best_XXXXXX.pt`（bf16 推理） |
| mid | `zh-common-sense-1b-mid` | `mid_best.pt` |
| SFT | `zh-common-sense-1b-sft` | `sft_1b_best.pt` |

统一脚本：`sft/upload_stage.py --repo <repo> --file <path> --name <name>`。
自动链 `mid_then_sft.sh` 已内置 mid 与 SFT 的上传步骤。
