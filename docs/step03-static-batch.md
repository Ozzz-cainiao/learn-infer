# Step 3: 静态 Batch

## 发现弧

Step 2 看到单请求 decode 每步只处理一个 token。Step 3 把多个 prompt 一起 tokenize，并通过 padding 组成固定 batch。

这个版本仍然使用 `model.generate()`，但它暴露了静态 batch 的核心限制：batch 的输出步数由最长请求决定。短请求即使已经拿到足够 token，也仍然占着 batch 位置，直到最长请求结束。

## 运行

默认示例是两个请求，目标输出长度分别是 `1` 和 `99`：

```bash
uv run python examples/step03_static_batch.py --device auto --new-tokens 1,99
```

对照组是两个长度均衡的请求：

```bash
uv run python examples/step03_static_batch.py --device auto --new-tokens 50,50
```

## Benchmark 观察

静态 batch 的调度槽位：

```text
scheduled_slots = batch_size * max(requested_new_tokens)
```

两个场景都生成 100 个有效 token：

| 场景 | 请求长度 | 有效 token | 调度槽位 | 浪费槽位 | 效率 |
| --- | --- | ---: | ---: | ---: | ---: |
| 长短不一 | 1, 99 | 100 | 198 | 98 | 50.5% |
| 长度均衡 | 50, 50 | 100 | 100 | 0 | 100.0% |

## 暴露的限制

静态 batch 要等整个 batch 完成后才能接新请求。短请求完成后留下的槽位不能被新请求复用。下一步自然要做 continuous batching：请求可以随时进入，完成后立即释放槽位。
