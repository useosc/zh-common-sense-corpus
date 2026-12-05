# 22 — 本地 1B 训练速度优化（2026-12-04）

硬件：RTX 4050 Laptop 6.44GB / 24 核 / 42.6GB RAM / Windows / torch 2.13+cu126。
模型：0.84B（d1536 / L32 / H16 / KV4 / FFN4096 / vocab 32768）。
基线：bf16 + 逐层梯度检查点 + bitsandbytes AdamW8bit，seq512 bs3 = **1,506 tok/s**。

## 一、最优结果

| 方案 | seq | bs | 峰值显存 | tok/s | 相对基线 |
|---|---|---|---|---|---|
| 基线（Adam8bit，未编译） | 512 | 3 | 5.17GB | 1,506 | 1.00× |
| 未编译 + fused RMSNorm | 512 | 4 | 5.37GB | 2,315 | 1.54× |
| 未编译 + RMSNorm + Lion | 512 | 4 | 5.37GB | 2,415 | 1.60× |
| **编译 + RMSNorm + Lion** | **512** | **4** | **5.51GB** | **2,865** | **1.90×** |
| 编译 + RMSNorm + Lion | 256 | 16 | 5.67GB | **3,145** | 2.09× |
| 编译 + RMSNorm + Lion | 128 | 32 | 5.67GB | **3,197** | 2.12× |
| 编译 + RMSNorm + Lion | 64 | 64 | 5.68GB | 3,230 | 2.14× |

推荐：**seq512 bs4，2,865 tok/s**（上下文够用）；追求极限可用 seq256 bs16（3,145）。

## 二、每项优化做了什么

1. **torch.compile（+24%）**：Windows 上默认不可用，见下一节修复
2. **融合 RMSNorm（+5%）**：`F.rms_norm(x, (d,), weight, eps)` 替代手写实现
3. **Lion 优化器（+3%，编译后 +30%）**：只有 1 个 bf16 状态，`sign` 更新，无二阶矩；
   编译后 Adam8bit 的 step 开销被放大（同配置 1,690 vs 3,197），Lion 的优势才显现
4. **batch 放大（+9%）**：梯度检查点下激活≈常数，bs4→16 才接近显存上限
5. **无效项**：GQA `enable_gqa`（慢 33%）、融合 QKV/SwiGLU（无收益）、fp16（≈bf16）、vocab16k（无收益）

## 三、torch.compile 在 Windows 上跑通的方法

两个坑：

1. **缺 libcuda 导入库**：Triton 编译 `driver.c` 时链接 `-lcuda` 失败
   - 解决：用 `pefile` 读 `C:\Windows\System32\nvcuda.dll` 的 769 个 `cu*` 导出，
     生成 `.def`，`dlltool -d nvcuda.def -l libcuda.a -k`，把 `libcuda.a` 放进
     `triton/backends/nvidia/lib/`
2. **`\\?\` 扩展路径**：Triton 给 gcc 传 `\\?\C:\...`，mingw gcc 打不开
   - 解决：在 import torch 前把 `triton.windows_utils.normalize_path` 替换成
     `os.path.abspath` 的普通路径

之后 `torch.compile(model)` 可用，首次编译约 90 秒，日常重启需重新编译一次。

## 四、每晚上限（22:00–07:00，9h）

| 配置 | tokens/晚 | 1B × 3B | 1B × 20B |
|---|---|---|---|
| 基线 1,506 | 48.8M | 61 晚 | 410 晚 |
| **优化 2,865（seq512）** | **92.8M** | **32 晚** | **216 晚** |
| 极限 3,197（seq128） | 103.6M | 29 晚 | 193 晚 |

## 五、下一步可尝试

1. `mode="max-autotune"` 编译（更慢的编译，可能 +5%）
2. 融合交叉熵（Liger）——logits 是 32k 词表的大头
3. 4-bit/块状优化器进一步省显存换 batch
4. 每两层 checkpoint（编译后可能不再是瓶颈）
5. 蒸馏/小词表（16k）配合更大 batch 重测

## 六、结论

- 本地 1B 从“能训”提升到 **2.1× 速度**：3,197 tok/s（seq128）/ 2,865（seq512）
- 每 9 小时约 **9,300 万 tokens**，1B × 3B 约一个月晚上
- 正式 1B × 20B 仍需云上 8×A100

## 七、落地到 train.py（2026-12-04）

把优化接进 `train/train.py` 后，发现两个新问题：

1. **fp32 权重**：train.py 默认 fp32 参数，1B 的权重+梯度+优化器状态约 12GB，
   溢出到共享显存，速度掉到 84 tok/s。改成 bf16 权重后恢复。
2. **梯度累积与 compile 冲突**：`grad_accum > 1` 时 compile 后每步从 0.3s 掉到
   13s（约 1/10）。原因未完全定位（怀疑 checkpoint 重算与多图交互），实测数据：

| 配置 | tok/s |
|---|---|
| compile + bs4 + accum1 | 2,731 |
| compile + bs4 + accum2 | **300** |
| compile 关 + bs4 + accum2 | 2,349 |
| **compile + bs8 + accum1** | **2,944** |
| compile + bs16 + accum1 | 1,708（溢出） |

结论：**用 batch 放大代替梯度累积**，bs8/accum1 是最优点（每步 4,096 tokens）。

最终配置 `configs/local_4050_6g.toml`：

- d1536 / L32 / H16 / KV4 / FFN4096 / seq512 / vocab32768
- batch 8，accum 1（4,096 tokens/步）
- Lion（lr 1e-4，betas 0.9/0.99）
- compile + fused RMSNorm + 逐层 checkpoint
- bf16 权重
- 实测约 **2,944 tok/s**，峰值显存约 5.7GB

夜间（22:00–07:00，9h）约 **9,540 万 tokens/晚**；1B × 3B 约 32 晚。

## 八、夜间调度

`scripts/run_nightly.ps1`：计算到 07:00 的剩余分钟数，调用
`train.py --resume --max-minutes N`，每 1,000 步保存 `last.pt`，中断后下次自动续训。
用任务计划程序设为每天 22:00 运行即可。


## 九、实测修正（长时间训练）

短时间 benchmark 会高估（GPU 时钟/热稳定），用 train.py 连续跑 10 步的真实速度：

| 配置 | 稳态 tok/s |
|---|---|
| bs8 / seq512 | 约 1,600 |
| **bs4 / seq512** | **约 1,830** |
| seq256 bs16 | 约 1,700 |

最终 config 采用 **bs4**：每步 2,048 tokens，夜间 9 小时约 **5,900 万 tokens**。

1B × 3B tokens 约 **51 个晚上**；1B × 20B 约 380 晚。

benchmark 与训练不一致的原因：压测每次只有 2–3 步、显存/时钟未进入稳态；实际训练以
metrics.jsonl 里的 	ok_per_s 为准。

## 十、第二波优化（2026-12-04）

### 1. compile_mode = max-autotune-no-cudagraphs

| 配置 | 稳态 tok/s | MFU |
|---|---|---|
| 默认 compile | 1,830 | 14.7% |
| **max-autotune-no-cudagraphs** | **2,299** | **19.4%** |

+26%，代价是首次编译约 **10 分钟**（夜间 9 小时训练摊薄后约 2%）。已写入 `v4_1b_local.toml`。

### 2. 每步固定开销（1B, bs4/seq512）

| 项 | 耗时 | 占比 |
|---|---|---|
| Lion 优化器 step（Python 循环 800+ 参数） | 87ms | 约 8% |
| grad clip / norm | 42ms | 约 4% |
| param norm（仅每 100 步一次） | 39ms | 忽略 |
| 其余为前向/反向计算 | 约 900ms | — |

foreach 版 Lion 实测反而更慢（1469ms，sign 需要额外分配），保留循环版。

### 3. 日志不阻塞训练

- SwanLab 改为**后台线程 + 队列**：`log()` 只入队，网络慢/断网最多丢指标，不阻塞训练
- `param_norm` 从每 20 步改为每 100 步
- 本地 `metrics.jsonl` 同步写，断网不丢
- 合计日志开销 < 0.2%

## 每晚上限（更新）

2,299 tok/s × 32,400s ≈ **7,450 万 tokens/晚**；1B × 3B 约 **40 晚**。

## 十一、磁盘抖动与最终速度（2026-12-04）

probe 只有 1,560 tok/s 的原因不是算力，是 **56GB bins 超出 42GB 内存**：
`np.memmap` 随机取 batch 时把 SSD 打到 100% 忙、GPU 只有 23W。

修复：`train/data.py` 改为**块缓冲**——顺序读 128MB 到内存，在块内随机采样：

- 读盘从随机 32KB 变成顺序大块，磁盘占用降到 ~5%
- GPU 功耗回到 76W，MFU 从 6% 升到 **22%**
- 稳态 **2,610–2,625 tok/s**

| 阶段 | tok/s | MFU |
|---|---|---|
| 修复前（随机 memmap） | 1,560 | 6% |
| 默认 compile + 块缓冲 | 2,620 | 22% |
| max-autotune（编译易 OOM，暂不用） | 2,299 | 19% |

每晚上限（9h）：**约 8,500 万 tokens**；1B × 3B 约 **35 晚**。

### 其他踩坑

1. 重复启动训练进程 → 两个进程抢 GPU，速度掉到 700；启动前先确认只有 1 个
2. `Set-Content -Encoding UTF8` 给 TOML 加了 BOM，`tomllib` 报 `Invalid statement`；
   配置一律用 write 工具或 UTF-8 without BOM
3. `np.random.randint` 的 high 超过 2^31 会报 `high is out of bounds for int32`，需 `dtype=np.int64`
