"""Qwen4 image parts follow their placeholders when tool results arrive out of call order.

Prime's Qwen4 renderer sorts consecutive tool results into call order. Its ``mm_items``
hold processed pixels, so the cookbook's Qwen4 renderer reports the image parts in the
order Prime emitted them. These tests run against the real tokenizer and image
processor at Prime's pin.
"""

from __future__ import annotations

import pytest
from support.images import lettered_png

from loops_cookbook.llm.factory import create_renderer

from .conftest import QWEN4_MODEL, QWEN4_REVISION, pinned_tokenizer

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "f",
            "parameters": {"type": "object", "properties": {"value": {"type": "integer"}}},
        },
    }
]
BASE = [{"role": "user", "content": "go"}]
CALLS = [
    {"id": "first", "type": "function", "function": {"name": "f", "arguments": {"value": 1}}},
    {"id": "second", "type": "function", "function": {"name": "f", "arguments": {"value": 2}}},
]
ASSISTANT = {"role": "assistant", "content": "", "tool_calls": CALLS}
COMPLETION = (
    "<tool_call>\n<function=f>\n<parameter=value>\n1\n</parameter>\n</function>\n</tool_call>"
    "<tool_call>\n<function=f>\n<parameter=value>\n2\n</parameter>\n</function>\n</tool_call>"
    "<|im_end|>"
)
SMALL = lettered_png((28, 28), label="S")
WIDE = lettered_png((333, 217), label="W")


@pytest.fixture(scope="module")
def qwen4_tokenizer():
    return pinned_tokenizer(QWEN4_MODEL, QWEN4_REVISION, "LOOPS_QWEN_TOKENIZER_CACHE")


@pytest.fixture
def renderer(qwen4_tokenizer):
    return create_renderer(
        QWEN4_MODEL, tokenizer=qwen4_tokenizer, chat_template_kwargs={"enable_thinking": False}
    )


def _result(call_id, image, text):
    content = [{"type": "image", "image": image}, {"type": "text", "text": text}]
    return {"role": "tool", "tool_call_id": call_id, "content": content}


# The results arrive in reverse call order: "second" (the wide image) is listed first.
REVERSED = [_result("second", WIDE, "second"), _result("first", SMALL, "first")]


def _images(rendered):
    return [(c.expected_tokens, c.data) for c in rendered.prompt_input.chunks if c.type == "image"]


def _tokens_alone(renderer, image):
    """The placeholder length ``image`` gets when it's the only image in a prompt."""
    alone = renderer.render([{"role": "user", "content": [{"type": "image", "image": image}]}])
    [(tokens, _)] = _images(alone)
    return tokens


def test_reversed_tool_results_keep_image_bytes_on_their_own_spans(renderer, qwen4_tokenizer):
    small, wide = _tokens_alone(renderer, SMALL), _tokens_alone(renderer, WIDE)
    assert small != wide  # otherwise a swap would keep the expected token counts

    rendered = renderer.render([*BASE, ASSISTANT, *REVERSED], TOOLS)

    text = qwen4_tokenizer.decode(list(rendered.ids))
    assert text.index("first") < text.index("second")  # rendered in call order
    assert _images(rendered) == [(small, SMALL), (wide, WIDE)]


def test_bridged_reversed_tool_results_match_a_full_render(renderer, qwen4_tokenizer):
    first = renderer.render(BASE, TOOLS)
    completion = tuple(qwen4_tokenizer.encode(COMPLETION))

    bridged = renderer.bridge(
        first.ids,
        completion,
        REVERSED,
        TOOLS,
        previous_messages=[*BASE, ASSISTANT],
        previous_prompt_input=first.prompt_input,
    )

    assert bridged is not None  # the call IDs let Prime order the results
    full = renderer.render([*BASE, ASSISTANT, *REVERSED], TOOLS)
    assert bridged.ids == full.ids
    assert _images(bridged) == _images(full)
    assert [data for _, data in _images(bridged)] == [SMALL, WIDE]
