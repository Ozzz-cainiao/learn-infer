# Step 2: Profile Prefill / Decode

## 发现弧

Step 1 跑通了真实模型推理，但 `model.generate()` 把关键过程包在一起。Step 2 直接调用 `model(...)`，把推理拆成两个阶段：

- Prefill：完整 prompt 输入模型，得到第一步 logits 和 `past_key_values`。
- Decode：之后每一步只输入上一个新 token，并复用 KV cache。

这样学员能第一次看到：推理不是只有“生成文本”，而是 prompt 处理和逐 token 生成两段成本。

## 运行

```bash
uv run python examples/step02_profile_prefill_decode.py --device auto --max-new-tokens 32
```

## Benchmark 观察

脚本输出：

| 指标 | 含义 |
| --- | --- |
| `prefill_seconds` | prompt 全量前向的时间 |
| `decode_seconds` | 逐 token decode 的总时间 |
| `tokens_per_second` | 输出 token 数除以总推理时间 |
| `device_memory_mb` | CUDA/MPS 上的设备内存占用 |

## 暴露的限制

KV cache 让 decode 每步只输入一个 token，但现在仍然只有一个请求。即使有 GPU/MPS，decode 阶段每步的 batch 维度仍然是 1，硬件利用率通常不高。下一步自然要把多个请求放在同一个 batch 里。
