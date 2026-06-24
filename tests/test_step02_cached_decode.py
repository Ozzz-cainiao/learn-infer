import pytest

from learn_infer.model import TokenCount, TokenId, ToyTransformer, token_sequence
from learn_infer.step01_single_request import generate_without_cache
from learn_infer.step02_cached_decode import benchmark_cache_reuse, generate_with_cache


def test_cached_decode_matches_uncached_generator_token_by_token() -> None:
    model = ToyTransformer.tiny()
    prompt = token_sequence((TokenId(1), TokenId(5), TokenId(3)))

    cached = generate_with_cache(model, prompt, TokenCount(6))
    uncached = generate_without_cache(model, prompt, TokenCount(6))

    assert cached.generated == uncached.generated
    assert cached.new_tokens == uncached.new_tokens


def test_cache_reuse_quantifies_prefill_decode_split() -> None:
    model = ToyTransformer.tiny()
    prompt = token_sequence((TokenId(2), TokenId(4), TokenId(6)))

    benchmark = benchmark_cache_reuse(model, prompt, TokenCount(4))

    assert benchmark.without_cache_tokens == TokenCount(18)
    assert benchmark.with_cache_tokens == TokenCount(6)
    assert benchmark.token_work_reduction == pytest.approx(2 / 3)
