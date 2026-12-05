# 31 — 本轮问题清单（2026-12-05）

> 目的：把这次云上训练踩过的坑、根因、修复方式记下来，避免重复。

## 数据与下载

1. **首次只下 6 个分片（12.9GB）**
   - 原因：镜像限速 + 磁盘只开 60GB，为赶时间做了取舍
   - 后果：语料覆盖不足，后续补下 42GB 花了 3 小时
   - 修复：磁盘预留余量后补全 27 片（281.8 亿 tokens）
   - 经验：下载前先算总大小、磁盘峰值、带宽 ETA

2. **续传 bug：Range 缺失导致文件被重复追加**
   - 现象：部分分片 2.6GB > 2GB
   - 修复：带 `Range: bytes=N-`，校验最终大小

3. **下载与训练抢磁盘**
   - 现象：训练从 19k 掉到 2k tok/s
   - 修复：先停训练、下完再训；不要在训练时做大文件写

## 磁盘

4. **checkpoint 膨胀到 9.5GB 撑爆磁盘**
   - 原因：AdamW 优化器状态 6.7GB 一起保存
   - 修复：`save_optimizer = false`，单个 3.2GB；加 disk guard 自动删旧 archive
   - 经验：每次 save 会写 `.tmp`，峰值是 2 倍文件大小

5. **`*.tmp` 残留 5.8GB**
   - 修复：保存前检查、异常后清理

## 环境

6. **沿用旧镜像（py3.8 + torch2.0）**
   - 后果：`F.rms_norm` 缺失、sm89 flash 不可用、compile+checkpoint 崩溃、SwanLab 装不上
   - 修复：实例内建 py3.11 + torch2.5 环境；`scripts/env_check.py` 开机校验
   - 经验：租机器时优先选新镜像，别用默认老镜像

7. **torch 安装源**
   - `download.pytorch.org` 和 huggingface.co 在 AutoDL 都不可达
   - 修复：用阿里云 pypi 镜像安装

## 训练逻辑

8. **最佳 checkpoint 被 max_steps 覆盖**
   - 原因：结束时保存用了 `cfg["max_steps"]` 而不是实际 step
   - 修复：用 `last_step` 保存

9. **优化器切换后加载旧状态崩溃**
   - 修复：捕获异常 + `opt.state.clear()`；checkpoint 记录 `optimizer_type`

10. **跳过阈值不合理**
    - 一开始 500 太低（初始化 grad≈1000，几乎全跳过）
    - 后来 5000 太高（后期 grad 只有 2，爆炸也不触发）
    - 修复：`skip_grad_norm_after` + `skip_grad_norm_late` 分层阈值，另加 loss 尖峰跳步

11. **保存/评测太频繁导致 GPU 周期停顿**
    - 修复：save 2000 步、archive 10000 步、eval 1000 步，全部配置化

## 可观测性

12. **SwanLab 云端不可用**
    - py3.8 旧版 API 422；新版要 py3.11
    - 修复：新环境直接上报；旧环境用外部 logger（已废弃）

13. **重复 run**
    - 原因：残留 `swan_logger.py` 未杀干净（pkill 匹配到自身 shell）
    - 修复：按精确路径杀进程

## 数据打乱

14. **块太大导致 slow domain drift**
    - 原因：64M tokens 连续块，块内来源单一
    - 修复：16M × 4 块混合（`block_mix`）
    - 遗留：仍缺文档级 shuffle，建议下次重建 bins 时做

## 备份

15. **云端连不上 HF**
    - 修复：改用 ModelScope（14MB/s），上传带 step 号的 archive

## 流量与带宽

16. **本地→云端 sftp 只有约 1MB/s**
    - 3.2GB checkpoint 传了 30 分钟
    - 经验：大文件走 HF/ModelScope 中转，本地只做编排


## 17. best_val 未持久化，best.pt 被更差的 checkpoint 覆盖（2026-12-06 凌晨）

- 现象：重启后 est_val 初始化为 inf，第一次 eval 无论好坏都会覆盖 best.pt；
  186k（val 4.1652）覆盖了真正的 178k（4.0835）
- 修复：checkpoint 增加 est_val 字段；resume 时恢复；只有 val 真正更低才写 best.pt
- 恢复方式：用 rchive/step_170000.pt（val 4.0861）回填 last.pt，并从 170k 续训
