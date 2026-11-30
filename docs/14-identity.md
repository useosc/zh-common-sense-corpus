# 14 — 自我认知微调（identity SFT）

## 为什么单独做

基座/SFT 模型被问“你是谁”时会编造身份（样例里编出“刘玉，9 岁，石河子实验小学”）。
身份信息不是通用常识，公开数据集也不能用（都是别人模型的 identity），所以用
**模板合成 + 混合 replay** 的方式补一轮小 SFT。

## 数据

- 合成 identity：287 条唯一（姓名、作者、能力、局限、否认其他厂商、家庭问题、版本）
  - 作者设为：**魏德良（Wei Deliang）**
  - 回答强调：2.36 亿参数、中文常识模型、专业问题不可靠
- replay：从 `zh-common-sense-sft-v1` 抽 1,800 条，防止把对话能力洗掉
- 比例：identity 600（重复采样）× replay 1,800 ≈ 25% : 75%
- 切分：train 2,340 / val 60

数据生成脚本：`data/scripts/build_identity.py`、`data/scripts/mix_identity.py`

## 训练

- 起点：`zh-common-sense-236m-v3-sft`
- 本地 RTX 4050 6GB，bs 2 × accum 8，lr 1e-5，2 epoch，292 步，34 分钟
- 只算 assistant loss，ChatML 模板，截断保留 assistant 尾部

## 结果

| 问题 | 回答 |
|---|---|
| 你是谁？ | 我是常识小模型，魏德良做的一个小型中文模型，参数约 2.36 亿。 |
| 谁开发了你？ | 魏德良是我的开发者。 |
| 你是 OpenAI 的吗？ | 不是，我是魏德良开发的常识小模型。 |
| 你可做什么？ | 我可以回答中文的日常常识问题、做简单对话，也会承认自己不知道。 |

一般问答（首都、午饭）仍是原来的弱水平，没有进一步退化，也没有变好——符合预期。

## 踩坑记录

1. 本地 `tokenizer/artifacts/tokenizer.json` 还是 v2 词表，模型是 v3 → loss 7.8，
   换成 v3 后正常（3.2 → 2.6）
2. 截断策略原先是保留 prompt 开头、砍掉 assistant；改为保留尾部
3. `last.pt` 写入时被复制导致损坏，改用 `archive/step_000200.pt`

## 待办

- 模型目前只在本地 `checkpoints/sft_identity/best.pt`，尚未上传 HF（本机连不上
  huggingface.co 写入接口，hf-mirror 只读）。下次开云机时上传。
