# 26 — 主流厂商怎么处理文档边界（EOD）

> 问题：预训练时文档之间用 `<|endoftext|>` 隔开，**跨文档的 attention 和"预测下一篇开头"要不要屏蔽？**

## 结论：业界分两派，没有统一答案

| 厂商 / 模型 | 跨文档 attention | 说明 |
|---|---|---|
| **Meta Llama 3** | **屏蔽**（不跨文档） | 官方博客："We trained the models on sequences of 8,192 tokens using a mask to ensure self-attention does not cross document boundaries" |
| **DeepSeek-V3** | **不屏蔽** | 技术报告："we implement the document packing method ... but do not incorporate cross-sample attention masking during training" |
| **AI2 OLMo** | 可配置，默认文档内 | olmo-core 文档列出 "Intra-document masking: uses document lengths to prevent attention across document boundaries"；OLMo 3 用 best-fit packing（Ding et al. 2024）减少切分 |
| **NVIDIA Megatron / NeMo** | 可配置 | 提供 `--reset-attention-mask`、`--reset-position-ids`、`--eod-mask-loss` 三个开关 |
| **OpenAI GPT-3** | 不屏蔽 | 早期做法：文档用 eos 拼接，直接跨文档预测 |
| **Qwen 系列** | 未明确披露 | 技术报告没有细讲文档 mask |

## 三种可选做法

### A. 什么都不做（DeepSeek-V3、GPT-3）

文档用 eos 拼接，attention 跨文档，loss 也不屏蔽：

```
x: ... 104,  0, 201 ...
y: ...   0, 201, 202 ...   ← 位置 0 后面照样预测 201
```

- 优点：最简单，100% token 利用
- 缺点：eos 的"终止"语义被削弱（你之前觉得怪的地方）

### B. 只屏蔽 EOD 后的 loss（Megatron `--eod-mask-loss`）

attention 仍跨文档，但"输入 eos、预测下一篇首 token"的位置不算 loss：

```
x: ... 104,  0, 201 ...
y: ...   0,  -1, 202 ...   ← 问号位置不计 loss
```

- 代价：每篇文档 1 个 token，约 **0.16%**（46M / 28B）
- 好处：eos 不会被要求"接下去"，终止语义更干净
- 实现最简单，不改模型

### C. 文档级 attention mask（Llama 3、OLMo、Megatron `--reset-attention-mask`）

每个文档独立注意力，跨文档完全不可见，位置编码通常也按文档重置：

```
文档A 的 token 只能看文档A；文档B 从位置 0 重新开始
```

- 优点：语义最干净
- 代价：需要文档边界 + mask；丢掉跨文档长程信息（一般影响很小）
- 实现成本最高

## 我们现在的选择

**A（不屏蔽）**：和 DeepSeek-V3 / GPT-3 一致，训练简单，已跑 8k+ 步正常收敛。

可选升级顺序（成本从低到高）：

1. **B**：`train/data.py` 里把 `x[:, :-1] == eos` 的位置对应 `y` 设为 -1，加配置开关
2. **C**：需要 bins 记录文档边界，或 tokenize 时同时输出边界索引；再用我们已有的 `attn_mask` 支持

## 参考

- Meta Llama 3 博客：<https://ai.meta.com/blog/meta-llama-3/>
- Llama 3 技术报告：<https://arxiv.org/abs/2407.21783>
- DeepSeek-V3 技术报告：<https://arxiv.org/abs/2412.19437>
- Megatron-LM 数据参数（reset-attention-mask / reset-position-ids / eod-mask-loss）：
  <https://github.com/NVIDIA/Megatron-LM>
- AI2 olmo-core 数据管线文档：<https://github.com/allenai/olmo-core>
- Ding et al., *Fewer Truncations*（best-fit packing）：<https://arxiv.org/abs/2402.01830>
- Krell et al., *Efficient Sequence Packing*：<https://arxiv.org/abs/2107.02027>
