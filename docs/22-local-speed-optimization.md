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
