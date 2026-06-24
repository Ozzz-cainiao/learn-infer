# Step 3: 静态 Batch

## 发现弧

Step 2 解决了单请求内部重复计算，但 decode 阶段仍然一次只处理一个请求。Step 3 把多个请求组成固定大小的 batch：一起 prefill，一起 decode。

实现上，`generate_static_batch()` 接收多个 `InferenceRequest`。每个请求仍然有自己的 KV cache；调度层保持固定 batch 大小，直到最长请求完成。

## 运行

```bash
uv run pytest tests/test_step03_static_batch.py
```

## Benchmark 观察

对比两个 batch：

| 场景 | 请求生成长度 | 有效 token | 调度槽位 | 浪费槽位 | decode 效率 |
| --- | --- | ---: | ---: | ---: | ---: |
| 长短不一 | 1, 99 | 100 | 198 | 98 | 50.5% |
| 长度均衡 | 50, 50 | 100 | 100 | 0 | 100.0% |

静态 batch 在长短不一场景下的吞吐比：

```text
50.5% / 100.0% = 50.5%
```

## 暴露的限制

短请求完成后仍然占着 batch 位置。新请求也必须等整个 batch 完成才能进入。这个限制不是“静态 batch 不够好”这种泛泛判断，而是具体场景下可以量化：同样 100 个有效输出 token，`1 + 99` 的请求组合要调度 198 个槽位，而 `50 + 50` 只需要 100 个槽位。下一步自然要让请求可以随时进出，也就是 continuous batching。
