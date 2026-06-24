from dataclasses import dataclass

from learn_infer.model import (
    TokenCount,
    TokenId,
    TokenSequence,
    ToyTransformer,
    greedy_token,
)
from learn_infer.step01_single_request import SingleRequestTrace, generate_without_cache


@dataclass(frozen=True, slots=True)
class CachedDecodeTrace:
    generated: tuple[TokenId, ...]
    new_tokens: tuple[TokenId, ...]
    computed_tokens: TokenCount


@dataclass(frozen=True, slots=True)
class CacheBenchmark:
    without_cache_tokens: TokenCount
    with_cache_tokens: TokenCount
    token_work_reduction: float


def generate_with_cache(
    model: ToyTransformer,
    prompt: TokenSequence,
    max_new_tokens: TokenCount,
) -> CachedDecodeTrace:
    prefill = model.forward(prompt)
    next_token = greedy_token(prefill.logits[-1])
    generated = (*prompt, next_token)
    new_tokens = [next_token]
    cache = prefill.cache
    computed_tokens = int(prefill.computed_tokens)

    for _ in range(max_new_tokens - 1):
        decode = model.forward((next_token,), cache)
        next_token = greedy_token(decode.logits[-1])
        generated = (*generated, next_token)
        new_tokens.append(next_token)
        cache = decode.cache
        computed_tokens += decode.computed_tokens

    return CachedDecodeTrace(
        generated=generated,
        new_tokens=tuple(new_tokens),
        computed_tokens=TokenCount(computed_tokens),
    )


def benchmark_cache_reuse(
    model: ToyTransformer,
    prompt: TokenSequence,
    max_new_tokens: TokenCount,
) -> CacheBenchmark:
    baseline: SingleRequestTrace = generate_without_cache(model, prompt, max_new_tokens)
    cached = generate_with_cache(model, prompt, max_new_tokens)
    reduction = 1.0 - (int(cached.computed_tokens) / int(baseline.computed_tokens))
    return CacheBenchmark(
        without_cache_tokens=baseline.computed_tokens,
        with_cache_tokens=cached.computed_tokens,
        token_work_reduction=reduction,
    )
