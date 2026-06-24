from learn_infer.model import TokenCount, TokenId, ToyTransformer, token_sequence
from learn_infer.step01_single_request import generate_without_cache


def test_handwritten_generator_matches_model_generate_token_by_token() -> None:
    model = ToyTransformer.tiny()
    prompt = token_sequence((TokenId(1), TokenId(5), TokenId(3)))

    trace = generate_without_cache(model, prompt, TokenCount(6))

    expected = model.generate(prompt, TokenCount(6))
    assert trace.generated == expected
    assert trace.generated[-6:] == trace.new_tokens


def test_without_cache_recomputes_the_whole_prefix_each_step() -> None:
    model = ToyTransformer.tiny()
    prompt = token_sequence((TokenId(2), TokenId(4), TokenId(6)))

    trace = generate_without_cache(model, prompt, TokenCount(4))

    assert trace.computed_tokens == TokenCount(18)
