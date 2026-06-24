# Step 1: 单请求推理

## 发现弧

第一步不解释 Transformer 内部结构，只回答一个更基础的问题：一次推理到底需要哪些外部组件？

这个脚本从真实 Hugging Face 模型开始：

- `AutoTokenizer`：把文本 prompt 变成 token ids。
- `AutoModelForCausalLM`：加载 `Qwen/Qwen3-0.6B`。
- `device`：选择 `cpu`、`mps`、`cuda` 或 `auto`。
- `model.generate()`：先用框架内置生成器跑通单请求推理。
- metrics：记录输入 token 数、输出 token 数、总耗时和 tokens/s。

## 运行

```bash
uv run python examples/step01_single_request.py --device auto --max-new-tokens 32
```

在 Apple Silicon 上可以显式使用：

```bash
uv run python examples/step01_single_request.py --device mps
```

## Benchmark 观察

这一阶段的指标很简单：

| 指标 | 含义 |
| --- | --- |
| `input_tokens` | prompt 被 tokenizer 切成多少 token |
| `output_tokens` | 生成了多少新 token |
| `elapsed_seconds` | 整个 `model.generate()` 的墙钟时间 |
| `tokens_per_second` | `output_tokens / elapsed_seconds` |

## 暴露的限制

`model.generate()` 把 prefill、decode、KV cache 和停止条件都藏起来了。我们知道推理跑通了，也知道总速度，但不知道时间花在 prompt 处理还是逐 token decode 上。下一步自然要拆开 profile：分别测 prefill 和 decode。
