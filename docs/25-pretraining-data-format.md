# 25 — 预训练数据格式与采样（从文本到 batch 的全过程）

> 回答三个问题：文档怎么用 `<|endoftext|>` 隔开？"512" 是什么？bin 怎么生成、训练怎么取？

## 1. 从文档到 token 流

假设我们有 3 篇文档（真实 tokenizer 会把字切成 subword，这里用编号示意）：

| 文档 | token 序列 |
|---|---|
| D1「今天天气很好」 | `[101, 102, 103, 104]` |
| D2「我喜欢吃苹果」 | `[201, 202, 203, 204]` |
| D3「常识很重要」 | `[301, 302, 303]` |

tokenize 时**每篇文档末尾追加 `<|endoftext|>`（ID 0）**，拼成一条连续流：

```
索引:  0    1    2    3    4   5    6    7    8    9   10   11   12   13
token:101  102  103  104   0  201  202  203  204   0  301  302  303   0
       └────── D1 ──────┘ eos └────── D2 ──────┘ eos └──── D3 ────┘ eos
```

这条流就是 `train.bin` 的全部内容——**没有文档边界标记，除了 0**。

## 2. "512" 是什么

512 是**上下文窗口长度**（`max_seq_len`），也就是模型一次看多少个 token 来预测下一个。

训练时从上面的流里随机切一段**连续 512 个 token**作为输入 `x`，把它们**右移一位**作为标签 `y`：

```
x = 流[i     : i+512]
y = 流[i + 1 : i+513]
```

模型看到 `x[t]` 时要预测 `y[t] = x[t+1]`。所以一条 512 的样本提供 **512 个预测任务**。

> 窗口可以跨文档：比如切在 D1 的 eos 前面，模型会看到 `... 104, 0, 201 ...`，
> 从而学会"遇到 0 表示换文档"。这是标准做法（GPT-3/LLaMA 同款），**不重置 attention**。

## 3. 一个 4 长度的小例子（512 的缩小版）

流长度 14，`L=4`，可用的起始位置是 `0..(14-4-1)=0..9`：

| start | x（输入 4 个） | y（标签 4 个） |
|---|---|---|
| 0 | `[101,102,103,104]` | `[102,103,104,0]` |
| 3 | `[104,0,201,202]` | `[0,201,202,203]` |
| 5 | `[201,202,203,204]` | `[202,203,204,0]` |
| 9 | `[0,301,302,303]` | `[301,302,303,0]` |

- start=3 和 start=9 都跨了文档边界
- 最后一个窗口的 y 最后一位是 eos（文档结束），模型学会"这里该结束了"

## 4. batch 是什么

`batch_size=4` 表示一次取 4 条长度为 512 的窗口：

```
x: [4, 512]  uint16 → 送 GPU 后变 int64
y: [4, 512]
```

每步预测 4×512 = **2,048 个 token**。加上 1 个梯度累积步就是 2,048 tokens/step
（我们的正式训练就是 batch 4 × accum 1 × seq 512）。

## 5. bins 是怎么生成的

`data/scripts/tokenize_parts.py`：

1. 读过滤后的 parquet（239 个 part）
2. 每条文档 `tokenizer.encode(text)`，末尾 append `<|endoftext|>`（ID 0）
3. 按文档 hash（`crc32(text) % 100`）分 1% 到 `val.bin`，其余进 `train.bin`
4. 写 uint16 小端字节（词表 32768 < 65536，所以 2 字节一个 token）
5. 合并分片，写 `meta.json`（tokenizer sha256、tokens_train/val、dtype）

规模对账：

| 项 | 值 |
|---|---|
| tokens_train | 28,183,728,094 |
| train.bin 字节 | 28,183,728,094 × 2 = **56,367,456,188** = 56.37GB ✅ |
| tokens_val | 281,510,901（0.56GB） |
| 文档数 | 46,198,859（train）/ 463,535（val） |

## 6. 训练时怎么取（块缓冲）

`train/data.py` 的 `TokenDataset`：

```
128MB 块 = 64,000,000 个 token
```

1. 随机选一个起点，**顺序读 128MB** 进内存（`np.fromfile`）
2. 在这个块里随机选 `batch_size` 个起点，切 512 窗口
3. 块用完（约 64M / 2048 ≈ 31,250 步）再读下一块

为什么不用整个 56GB memmap 随机读：文件比内存大，随机读会把 SSD 打满，
GPU 等数据（我们实测只有 1,560 tok/s）；块缓冲把它变成顺序读，恢复到 2,600 tok/s。

## 7. 和 SFT 打包的区别

| | 预训练 | SFT |
|---|---|---|
| 组织 | 文档 + eos 拼成一条流 | 多条对话样本打包 |
| 窗口 | 随机切 512 | 贪心填满 max_len |
| attention | 全局 causal（跨文档可见） | **块对角 mask**（样本间不可见） |
| 位置 | 窗口内 0..511 | 每条样本从 0 重置 |
| 边界符 | eos 在文档之间 | eos 在样本之间 |

预训练不重置是因为语言建模本来就要跨文档学习；SFT 重置是因为对话样本之间**不应该**
互相看到，否则会泄题（样本 B 看到样本 A 的答案）。

## 8. 代码位置

| 功能 | 文件 |
|---|---|
| tokenize → bins | `data/scripts/tokenize_parts.py` |
| 数据读取/块缓冲 | `train/data.py` |
| 训练循环/取 batch | `train/train.py` |
| bins 元信息 | `data/processed/v4/meta.json` |


## 9. 数据打乱策略（2026-12-05 更新）

### 生成 bins 时：不打乱

- `tokenize_parts.py` 按 parquet part 顺序处理，文档之间只插入 `<|endoftext|>`
- val 集按 `crc32(text) % 100 == 0` 确定性抽取（约 1% 文档）
- 所以 `train.bin` 的顺序等于原始语料顺序，**没有做全局 shuffle**

### 训练时：block 级 shuffle + block 内随机窗口

`train/data.py` 的 `TokenDataset`：

- 把整个 `train.bin` 切成 **128MB 块（64,000,000 tokens）**
- 每次 refill 顺序读一个块到内存
- 在块内随机选 `batch × seq` 的起点

默认（旧行为）是 **顺序块**：block 按文件顺序推进，只在块内随机。

新行为（`block_shuffle = true`，2026-12-05 起云端启用）：

```python
self.order = np.random.permutation(self.n_blocks)   # 全语料 block 顺序打乱
...
self.pos = int(self.order[self.ptr]) * self.block   # 每次 refill 取随机块
```

- 全语料 block 顺序随机，每轮（`n_blocks` 个块）重新洗牌
- 好处：不会连续几小时只看同一段语料，避免来源/领域偏斜
- 代价：基本没有，仍然是 128MB 顺序大块读，只是块位置随机

### 规模换算

| 语料 | tokens | block 数（64M/块） |
|---|---|---|
| 本地完整 bins | 281.8 亿 | 约 440 块 |
| 云端 6 分片 | 64.4 亿 | 约 100 块 |

### 为什么不做 token 级全局 shuffle

- 56GB 数据无法整体载入内存排序
- 真全局 shuffle 需要外部排序或随机索引表，收益相比 block 级 shuffle 很小
- 业界常见做法也是 document-level shuffle 或 block/sequence packing（GPT-3、Llama 系列），
  不做 token 级全局打乱

### 代码位置

- `train/data.py::TokenDataset._refill`
- `train/train.py`：`TokenDataset(..., block_shuffle=cfg.get("block_shuffle", False))`
- 配置：`configs/cloud_4090d_24g.toml` 里 `block_shuffle = true`


## 10. 2026-12-05：多块混合（解决 loss 缓慢漂移）

原来的块缓冲是 **64M tokens 一个连续块**，块内虽然是随机窗口，但整块来自语料里连续的一段，
所以领域构成会缓慢变化，loss 表现为"慢慢爬/慢慢掉"，而不是单点尖峰。

现在改成 **16 个块 × 1M tokens 常驻内存，每个 batch 随机从其中一个块取**：

```toml
block_tokens = 1000000
block_mix = 16
block_shuffle = true
```

- 内存占用约 16 × 2MB = 32MB
- 每个 batch 的样本来源在 4 个随机块之间轮换，分布更均匀
- I/O 仍是顺序大块读，不受影响

### 打乱的层次（明确一下）

| 层次 | 是否打乱 | 说明 |
|---|---|---|
| 文档级 | 否（仅离线过滤/hash 分 val） | bins 保持语料顺序，文档间用 eos 分隔 |
| 块级 | ✅ | 块顺序随机（block_shuffle） |
| 块内窗口 | ✅ | 随机起点切 512 窗口 |
| token 级全局 | ❌ | 成本高、收益低，业界也基本不做 |


## 11. 2026-12-05：内存内文档级 shuffle（最终方案）

不需要重建 bins、不需要额外磁盘：

1. 从 `train.bin` 随机位置读入一个 chunk（默认 800 万 tokens）
2. 用 `<|endoftext|>`（id 0）切出文档边界，丢掉首尾不完整文档
3. **对文档列表做随机排列**
4. 拼接成 buffer；4 个这样的 buffer 常驻内存，batch 随机取其中一个

```toml
block_tokens = 8000000
block_mix = 4
doc_shuffle = true
```

- 内存：4 × 16MB = 64MB
- 磁盘：0 额外占用（这很关键，实例盘只有 89GB，bins 已占 57GB）
- 每消费完一个 buffer（约 1953 个 batch）再随机读一个新 chunk，重新切文档并打乱

### 与之前的区别

| 版本 | 打乱粒度 | 问题 |
|---|---|---|
| 64M 连续块 | 块内窗口随机 | 领域缓慢漂移 |
| 16M/4M/1M + 块混合 | 块间随机 | 仍是连续语料，只能减轻 |
| **8M chunk + 文档级 shuffle ×4** | **文档级** | 接近主流做法 |

### 局限

- shuffle 只在 chunk 内做文档级排列；跨 chunk 的全局顺序由"随机选 chunk"提供
- 未做 token 级全局 shuffle（业界也不做）
