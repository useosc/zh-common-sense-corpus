# 24 — 236M 模型推理加速（2026-12-04）

目标：把 `checkpoints/v3_local/best.pt`（236M）的网页推理从“一杯茶”提速到实时。

## 结果

| 方案 | tok/s | ms/token | 相对基线 |
|---|---|---|---|
| 基线（eager，KV cache 用 torch.cat，已预热） | 10.8 | 92.6 | 1.0× |
| 基线 bf16 | 9.4 | 106 | 0.9× |
| **静态 KV + CUDA Graph** | **228.9** | 4.37 | **21.2×** |
| **+ 融合 QKV/SwiGLU/RMSNorm** | **247.8** | **4.04** | **22.9×** |

测试条件：RTX 4050 6GB，236M 模型，prompt 64 + 生成 64，greedy，seq 上限 512。

## 为什么基线这么慢

1. 每 token 737 个 CUDA kernel，kernel 启动开销占大头
2. `torch.cat` 把 KV cache 每步复制一次（O(n²) 字节）
3. Python 生成循环每步都有调度开销

## 方案

1. **静态 KV cache**：预分配 `[1, n_kv, 512, head_dim]` 的 k/v，用 `index_copy_` 写入，
   彻底去掉 `torch.cat`
2. **CUDA Graph**：把整个 decode step（embed → 22 层 → lm_head）捕获成一张图，
   每 token 只 `graph.replay()` 一次，737 次启动变 1 次
3. **定长注意力掩码**：每步都对 512 长度做注意力，用 `arange <= pos` 的 mask 屏蔽未来；
   形状固定才能进图，额外注意力 FLOPs 很小（<5%）
4. **算子融合**：QKV 合成一个 Linear、gate/up 合成一个 Linear、RMSNorm 用 `F.rms_norm`
5. **bf16 权重 + `inference_mode`**

## 限制

- CUDA Graph 需要固定 batch=1、固定 max_len=512；换 batch 要重新捕获
- 采样温度/采样逻辑放在图外（图只输出 logits）
- 首次捕获约几秒，之后固定开销

## 下一步

1. 接进 `demo/app_v3.py`：启动时捕获图，请求走 `graph.replay()`
2. 并发请求：捕获 batch=2/4 的图，做小批量合并
3. 投机解码（用 30M 小模型 draft）可再 1.5–2×
4. 更激进的 kernel 融合（SDPA + GEMV）理论上能到 1ms/token，但需要 Triton 自定义 kernel

## 已接入 demo（2026-12-04）

- `demo/fast_infer.py`：`FastLM`，负责融合算子、静态 KV、CUDA Graph 捕获、逐 token 流式
- `demo/app_v3.py`：
  - `load()` 为每个模型单独缓存，切换不再重载/重捕获
  - `/api/gen`、`/api/chat` 走 `_generate_ids` → `FastLM.stream`
  - `/api/gen/stream`、`/api/chat/stream` 走 `FastLM.stream`，SSE 每 2 token 合并推送
  - 启动时预热所有存在的模型（各 20 token），避免笔记本 GPU 空闲降频

实测（已预热，prompt 短、生成 80 token）：

| 模型 | 流式 tok/s |
|---|---|
| v3 基座 | 106 |
| sft | 140 |
| sft-id | 113 |

非流式接口约 157–203 tok/s。相比原实现（约 10–74 tok/s）提升 **15–20×**。

两个坑：

1. 笔记本 GPU 空闲会降到 210MHz，**第一次请求**会慢 10–30 秒；必须预热
2. 之前切换模型时 `_cache.clear()` 导致每次换模型都重载+重捕获图，第一次请求极慢；
   改成按模型名缓存后消失

## 使用

```powershell
python demo/app_v3.py   # http://127.0.0.1:7863
```

页面里的模型选择、`n`（生成 token 数）、`temp` 都照旧；流式输出会以 2 token 为粒度刷新。
