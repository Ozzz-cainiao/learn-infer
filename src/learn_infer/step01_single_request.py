from dataclasses import dataclass

from learn_infer.model import (
    TokenCount,
    TokenId,
    TokenSequence,
    ToyTransformer,
    greedy_token,
)


@dataclass(frozen=True, slots=True)
class SingleRequestTrace:
    generated: tuple[TokenId, ...]
    new_tokens: tuple[TokenId, ...]
    computed_tokens: TokenCount


def generate_without_cache(
    model: ToyTransformer,
    prompt: TokenSequence,
    max_new_tokens: TokenCount,
) -> SingleRequestTrace:
    generated = prompt
    new_tokens: list[TokenId] = []
    computed_tokens = 0

    for _ in range(max_new_tokens):
        output = model.forward(generated)
        next_token = greedy_token(output.logits[-1])
        generated = (*generated, next_token)
        new_tokens.append(next_token)
        computed_tokens += output.computed_tokens

    return SingleRequestTrace(
        generated=tuple(TokenId(int(token)) for token in generated),
        new_tokens=tuple(new_tokens),
        computed_tokens=TokenCount(computed_tokens),
    )
