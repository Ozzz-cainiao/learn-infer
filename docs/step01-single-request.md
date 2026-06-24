# Step 1: 单请求推理

## 发现弧

问题：Transformer 推理的最小单元是什么？

实现：不用 `model.generate()`，手写一个 greedy decode 循环。每一步把当前完整 prefix 送进 `model.forward()`，取最后一个位置的 logits，选择 argmax token，再把 token 追加到 prefix。

验证：手写 generator 与 `ToyTransformer.generate()` 逐 token 完全一致。

## 运行

```bash
uv run pytest tests/test_step01_single_request.py
```

## Benchmark 观察

这个版本没有 KV cache。生成 4 个新 token，prompt 长度为 3 时，每一步分别计算 3、4、5、6 个 token，总计算 token 数是 18。

```text
3 + 4 + 5 + 6 = 18
```

## 暴露的限制

无 cache 的单请求推理会重复计算已经出现过的 prefix。这个限制可以量化为：生成长度越长，重复计算越多。下一步自然要把已经算过的 key/value 保存起来，让 decode 每步只输入 1 个新 token。
