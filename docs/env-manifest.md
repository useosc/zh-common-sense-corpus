# 环境清单与开机校验

## 为什么要校验

2026-12-05 的实例用的是 AutoDL 老镜像：

| 项 | 本地 | 云端（旧镜像） |
|---|---|---|
| Python | 3.13 | **3.8** |
| torch | 2.13 | **2.0** |
| CUDA | 12.6 | 11.8 |
| GPU | 4050 6GB | 4090D 24GB |

由此踩了一串坑：`F.rms_norm` 不存在、flash attention 在 sm89 不可用、
compile + 梯度检查点 FakeTensor 崩溃、`tomllib` 缺失、SwanLab 装不了。

**开机第一件事：跑 `python scripts/env_check.py`。** 有 WARN 先解决，不要带病开训。

## 目标环境（下次租机器直接选这个镜像）

| 项 | 要求 |
|---|---|
| Python | ≥ 3.10（推荐 3.11） |
| PyTorch | ≥ 2.4（推荐 2.4/2.5，CUDA 12.1+） |
| CUDA | 12.1+ |
| GPU | sm80+，24GB 显存优先 |

AutoDL 创建实例时在「镜像」里选 **PyTorch 2.4.0 / Python 3.11 / CUDA 12.1** 这类基础镜像，
不要用默认的老 base 镜像。

## 开机流程

```powershell
# 1. 实例启动后，先校验环境
python scripts\adl_exec.py "/root/miniconda3/bin/python scripts/env_check.py; echo EXIT=$?"

# 2. 有 ERROR 就停，别开训
# 3. 再下载数据（HF/hf-mirror）并训练
```

## run_meta.json 记录的环境

训练开始时写入：

```json
{"env": {"python": "3.11.x", "torch": "2.5.1", "cuda": "12.1", "gpu": "NVIDIA GeForce RTX 4090 D"}}
```

方便以后对比“哪个环境出的结果”。
