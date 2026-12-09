# Playground（本地推理 UI）

预训练续写 + SFT 对话 + 双模型对比 + 分词器可视化，纯本地、Flask + 原生前端。

## 启动

```powershell
cd D:\deepseek\zh-common-sense-corpus
python demo\playground\app.py
# 打开 http://127.0.0.1:7865
```

或：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_playground.ps1
```

## 功能

| 模块 | 说明 |
|---|---|
| 模型卡片 | Base（199.6k 步，val 3.5731）/ SFT v1（5.5k 步，val 3.4190），点击按需加载 |
| SFT 对话 | 套用 `<|im_start|>user … <|im_end|><|im_start|>assistant` 模板，保留最近 6 轮 |
| Base 续写 | 纯文本续写，不套模板，用于对比“基座 vs SFT” |
| 双模型对比 | 同一问题并排生成，直观看出 SFT 改变了什么 |
| 分词器 | 字符→token 高亮（颜色按 id）、id/hex 悬停、压缩比、roundtrip 校验、特殊 token |
| 参数 | max tokens、温度、top-k、重复惩罚 |
| 导出 | 会话导出 JSONL |

## 设计参考

- HuggingFace Tokenizer Playground（分词可视化）
- LMSYS Chatbot Arena / OpenAI Playground（对话与参数面板）
- 本地推理用 `demo/fast_infer.py`：静态 KV + CUDA Graph，单卡 6GB 可跑两个 1B bf16

## 注意

- 上下文窗口 512 tokens，超长自动截断（保留尾部）
- 两个模型同时加载约 3.6GB 显存；OOM 时后端会先卸载其他模型再重试
