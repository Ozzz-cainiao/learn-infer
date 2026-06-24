from dataclasses import dataclass

from learn_infer.model import (
    KVCache,
    TokenCount,
    TokenSequence,
    ToyTransformer,
    greedy_token,
)


@dataclass(frozen=True, slots=True)
class InferenceRequest:
    prompt: TokenSequence
    max_new_tokens: TokenCount


@dataclass(frozen=True, slots=True)
class BatchRow:
    generated: TokenSequence
    new_tokens: TokenSequence
    cache: KVCache


@dataclass(frozen=True, slots=True)
class StaticBatchTrace:
    rows: tuple[BatchRow, ...]
    scheduled_decode_slots: TokenCount
    useful_decode_tokens: TokenCount
    wasted_decode_slots: TokenCount
    decode_efficiency: float


@dataclass(frozen=True, slots=True)
class StaticBatchBenchmark:
    uneven_efficiency: float
    balanced_efficiency: float
    throughput_ratio: float
    wasted_slots: TokenCount


def generate_static_batch(
    model: ToyTransformer,
    requests: tuple[InferenceRequest, ...],
) -> StaticBatchTrace:
    max_new_tokens = TokenCount(
        max(int(request.max_new_tokens) for request in requests),
    )
    rows = tuple(_prefill_row(model, request) for request in requests)

    for step in range(1, max_new_tokens):
        rows = tuple(
            _decode_row(model, row) if step < request.max_new_tokens else row
            for request, row in zip(requests, rows, strict=True)
        )

    useful_tokens = TokenCount(sum(int(request.max_new_tokens) for request in requests))
    scheduled_slots = TokenCount(len(requests) * int(max_new_tokens))
    wasted_slots = TokenCount(int(scheduled_slots) - int(useful_tokens))
    return StaticBatchTrace(
        rows=rows,
        scheduled_decode_slots=scheduled_slots,
        useful_decode_tokens=useful_tokens,
        wasted_decode_slots=wasted_slots,
        decode_efficiency=int(useful_tokens) / int(scheduled_slots),
    )


def benchmark_static_batch_lengths(
    model: ToyTransformer,
    uneven_requests: tuple[InferenceRequest, ...],
    balanced_requests: tuple[InferenceRequest, ...],
) -> StaticBatchBenchmark:
    uneven = generate_static_batch(model, uneven_requests)
    balanced = generate_static_batch(model, balanced_requests)
    return StaticBatchBenchmark(
        uneven_efficiency=uneven.decode_efficiency,
        balanced_efficiency=balanced.decode_efficiency,
        throughput_ratio=uneven.decode_efficiency / balanced.decode_efficiency,
        wasted_slots=uneven.wasted_decode_slots,
    )


def _prefill_row(model: ToyTransformer, request: InferenceRequest) -> BatchRow:
    prefill = model.forward(request.prompt)
    next_token = greedy_token(prefill.logits[-1])
    return BatchRow(
        generated=(*request.prompt, next_token),
        new_tokens=(next_token,),
        cache=prefill.cache,
    )


def _decode_row(
    model: ToyTransformer,
    row: BatchRow,
) -> BatchRow:
    decode = model.forward((row.new_tokens[-1],), row.cache)
    next_token = greedy_token(decode.logits[-1])
    return BatchRow(
        generated=(*row.generated, next_token),
        new_tokens=(*row.new_tokens, next_token),
        cache=decode.cache,
    )
