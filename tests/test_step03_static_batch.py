import pytest

from learn_infer.model import TokenCount, TokenId, ToyTransformer, token_sequence
from learn_infer.step02_cached_decode import generate_with_cache
from learn_infer.step03_static_batch import (
    InferenceRequest,
    benchmark_static_batch_lengths,
    generate_static_batch,
)


def test_static_batch_matches_individual_cached_decode_per_request() -> None:
    model = ToyTransformer.tiny()
    requests = (
        InferenceRequest(token_sequence((TokenId(1), TokenId(5))), TokenCount(2)),
        InferenceRequest(token_sequence((TokenId(2), TokenId(4))), TokenCount(4)),
        InferenceRequest(token_sequence((TokenId(3), TokenId(6))), TokenCount(3)),
    )

    trace = generate_static_batch(model, requests)

    expected = tuple(
        generate_with_cache(model, request.prompt, request.max_new_tokens).generated
        for request in requests
    )
    assert tuple(row.generated for row in trace.rows) == expected


def test_static_batch_quantifies_placeholder_waste() -> None:
    model = ToyTransformer.tiny()
    prompt = token_sequence((TokenId(1), TokenId(5), TokenId(3)))
    uneven = (
        InferenceRequest(prompt, TokenCount(1)),
        InferenceRequest(prompt, TokenCount(99)),
    )
    balanced = (
        InferenceRequest(prompt, TokenCount(50)),
        InferenceRequest(prompt, TokenCount(50)),
    )

    benchmark = benchmark_static_batch_lengths(model, uneven, balanced)

    assert benchmark.wasted_slots == TokenCount(98)
    assert benchmark.balanced_efficiency == 1.0
    assert benchmark.uneven_efficiency == pytest.approx(100 / 198)
    assert benchmark.throughput_ratio == pytest.approx(100 / 198)
