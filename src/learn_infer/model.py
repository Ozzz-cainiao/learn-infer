from dataclasses import dataclass
from math import exp, sin, sqrt
from typing import Final, NewType

TokenId = NewType("TokenId", int)
TokenCount = NewType("TokenCount", int)
Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]
TokenSequence = tuple[TokenId, ...]

VOCAB_SIZE: Final = 17
HIDDEN_SIZE: Final = 16
MAX_POSITIONS: Final = 256


@dataclass(frozen=True, slots=True)
class TransformerWeights:
    token_embedding: Matrix
    position_embedding: Matrix
    query_projection: Matrix
    key_projection: Matrix
    value_projection: Matrix
    output_projection: Matrix
    lm_head: Matrix


@dataclass(frozen=True, slots=True)
class ForwardOutput:
    logits: Matrix
    cache: "KVCache"
    computed_tokens: TokenCount


@dataclass(frozen=True, slots=True)
class KVCache:
    keys: Matrix
    values: Matrix


@dataclass(frozen=True, slots=True)
class ToyTransformer:
    weights: TransformerWeights

    @classmethod
    def tiny(cls) -> "ToyTransformer":
        weights = TransformerWeights(
            token_embedding=_matrix(VOCAB_SIZE, HIDDEN_SIZE, 0.11),
            position_embedding=_matrix(MAX_POSITIONS, HIDDEN_SIZE, 0.23),
            query_projection=_matrix(HIDDEN_SIZE, HIDDEN_SIZE, 0.37),
            key_projection=_matrix(HIDDEN_SIZE, HIDDEN_SIZE, 0.41),
            value_projection=_matrix(HIDDEN_SIZE, HIDDEN_SIZE, 0.53),
            output_projection=_matrix(HIDDEN_SIZE, HIDDEN_SIZE, 0.67),
            lm_head=_matrix(HIDDEN_SIZE, VOCAB_SIZE, 0.79),
        )
        return cls(weights=weights)

    def forward(
        self,
        token_ids: TokenSequence,
        cache: KVCache | None = None,
    ) -> ForwardOutput:
        past_tokens = TokenCount(0 if cache is None else len(cache.keys))
        hidden = _input_embeddings(self.weights, token_ids, past_tokens)
        queries = _matmul(hidden, self.weights.query_projection)
        keys = _matmul(hidden, self.weights.key_projection)
        values = _matmul(hidden, self.weights.value_projection)
        context, next_cache = _causal_attention(queries, keys, values, cache)
        logits = _matmul(
            _matmul(context, self.weights.output_projection),
            self.weights.lm_head,
        )
        return ForwardOutput(
            logits=logits,
            cache=next_cache,
            computed_tokens=TokenCount(len(token_ids)),
        )

    def generate(
        self,
        prompt: TokenSequence,
        max_new_tokens: TokenCount,
    ) -> TokenSequence:
        generated = prompt
        for _ in range(max_new_tokens):
            output = self.forward(generated)
            next_token = greedy_token(output.logits[-1])
            generated = (*generated, next_token)
        return generated


def token_sequence(tokens: tuple[TokenId, ...]) -> TokenSequence:
    return tokens


def greedy_token(scores: Vector) -> TokenId:
    best_index = 0
    best_score = scores[0]
    for index, score in enumerate(scores[1:], start=1):
        if score > best_score:
            best_index = index
            best_score = score
    return TokenId(best_index)


def _matrix(rows: int, columns: int, phase: float) -> Matrix:
    return tuple(
        tuple(0.2 * sin((row + 1) * (column + 1) * phase) for column in range(columns))
        for row in range(rows)
    )


def _input_embeddings(
    weights: TransformerWeights,
    token_ids: TokenSequence,
    position_offset: TokenCount,
) -> Matrix:
    return tuple(
        _add_vectors(
            weights.token_embedding[int(token_id)],
            weights.position_embedding[int(position_offset) + position],
        )
        for position, token_id in enumerate(token_ids)
    )


def _causal_attention(
    queries: Matrix,
    keys: Matrix,
    values: Matrix,
    cache: KVCache | None,
) -> tuple[Matrix, KVCache]:
    rows: list[Vector] = []
    empty: Matrix = ()
    previous_keys = empty if cache is None else cache.keys
    previous_values = empty if cache is None else cache.values
    all_keys = (*previous_keys, *keys)
    all_values = (*previous_values, *values)
    past_tokens = len(previous_keys)
    width = len(queries[0])
    for position, query in enumerate(queries):
        visible_tokens = past_tokens + position + 1
        visible_keys = all_keys[:visible_tokens]
        visible_values = all_values[:visible_tokens]
        weights = _softmax(
            tuple(_dot(key, query) / sqrt(width) for key in visible_keys),
        )
        rows.append(_weighted_sum(weights, visible_values))
    return tuple(rows), KVCache(keys=all_keys, values=all_values)


def _matmul(left: Matrix, right: Matrix) -> Matrix:
    columns = _transpose(right)
    return tuple(tuple(_dot(row, column) for column in columns) for row in left)


def _transpose(matrix: Matrix) -> Matrix:
    return tuple(
        tuple(row[column] for row in matrix) for column in range(len(matrix[0]))
    )


def _add_vectors(left: Vector, right: Vector) -> Vector:
    return tuple(
        left_value + right_value
        for left_value, right_value in zip(left, right, strict=True)
    )


def _dot(left: Vector, right: Vector) -> float:
    return sum(
        left_value * right_value
        for left_value, right_value in zip(left, right, strict=True)
    )


def _weighted_sum(weights: Vector, rows: Matrix) -> Vector:
    return tuple(
        sum(weight * row[column] for weight, row in zip(weights, rows, strict=True))
        for column in range(len(rows[0]))
    )


def _softmax(scores: Vector) -> Vector:
    peak = max(scores)
    exp_scores = tuple(exp(score - peak) for score in scores)
    denominator = sum(exp_scores)
    return tuple(score / denominator for score in exp_scores)
