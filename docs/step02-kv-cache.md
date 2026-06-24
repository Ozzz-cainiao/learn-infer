# Step 2: Prefill / Decode 与 KV Cache

## 发现弧

Step 1 暴露的问题是：每生成一个 token，都重新计算整个 prefix。

Step 2 的实现把推理拆成两个阶段：

- Prefill：输入完整 prompt，计算 logits，同时保存每层已经算过的 key/value。
- Decode：每一步只输入上一步生成的新 token，并把它的 key/value 追加到 cache。

## 运行

```bash
uv run pytest tests/test_step02_cached_decode.py
```

## Benchmark 观察

同样是 prompt 长度 3、生成 4 个新 token：

| 实现 | 计算 token 数 |
| --- | ---: |
| Step 1 无 cache | 18 |
| Step 2 KV cache | 6 |

KV cache 版本的 token 计算量减少：

```text
1 - 6 / 18 = 66.7%
```

## 暴露的限制

Cache 解决的是单请求内部的重复计算。它没有解决 GPU 利用率问题：一次仍然只处理一个请求，decode 阶段每步只喂 1 个 token，计算粒度太小。下一步自然要把多个请求放进同一个 batch 里同时推理。
