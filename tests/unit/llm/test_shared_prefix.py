"""How much of a sampled prefix a Nemotron bridge repeats, across block boundaries."""

import random

import pytest

from loops_cookbook.llm.renderer_extensions.nemotron import _BLOCK, _shared_prefix


def _walked(tokens, kept):
    for k, (token, expected) in enumerate(zip(tokens, kept)):
        if token != expected:
            return k
    return min(len(tokens), len(kept))


EDGES = sorted({0, 1, _BLOCK - 1, _BLOCK, _BLOCK + 1, 2 * _BLOCK + 3})


@pytest.mark.parametrize("prompt_length", EDGES)
@pytest.mark.parametrize("completion_length", [0, 1, _BLOCK + 2])
@pytest.mark.parametrize("change", ["none", "differs", "cut", "longer"])
@pytest.mark.parametrize("kind", [list, tuple])
def test_the_shared_prefix_is_the_tokens_walked_one_by_one(
    prompt_length, completion_length, change, kind
):
    rng = random.Random(prompt_length * 31 + completion_length)
    prompt = [rng.randrange(5) for _ in range(prompt_length)]
    completion = [rng.randrange(5) for _ in range(completion_length)]
    tokens = [*prompt, *completion, 7, 8]
    if change == "differs" and len(tokens) > 2:
        tokens[rng.randrange(len(tokens) - 2)] += 10
    elif change == "cut":
        tokens = tokens[: rng.randrange(len(tokens) + 1)]
    elif change == "longer":
        tokens = [*tokens, *range(_BLOCK)]
    expected = _walked(tokens, [*prompt, *completion])
    assert _shared_prefix(kind(tokens), kind(prompt), kind(completion)) == expected
