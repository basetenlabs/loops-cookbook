"""The bridge gives the previous turn's call IDs to renderers that sort tool results by them."""

import pytest

from loops_cookbook.llm.prime import PrimeRenderer, _previous_tool_call_ids


def _assistant(*ids):
    calls = [
        {"id": i, "type": "function", "function": {"name": "bash", "arguments": {}}} for i in ids
    ]
    return {"role": "assistant", "content": "", "tool_calls": calls}


NEW = [
    {"role": "tool", "tool_call_id": "b", "content": "/"},
    {"role": "tool", "tool_call_id": "a", "content": "x"},
]


class _Recording:
    """A text renderer that records the options its bridge receives and declines."""

    is_multimodal = False

    def __init__(self, *, supports_ids):
        if supports_ids:
            self.supports_previous_tool_call_ids = True
        self.options = None

    def get_stop_token_ids(self):
        return [0]

    def bridge_to_next_turn(self, prompt_ids, completion_ids, messages, **options):
        """Record the options. Returning nothing declines the bridge."""
        self.options = options


def test_the_ids_come_from_the_last_assistant_turn_in_call_order():
    previous = [{"role": "user", "content": "go"}, _assistant("a", "b")]
    assert _previous_tool_call_ids(previous) == ["a", "b"]


@pytest.mark.parametrize(
    "previous",
    [
        [],
        [{"role": "user", "content": "go"}],
        [{"role": "assistant", "content": "done"}],
        [_assistant("a", "")],
        [_assistant("a", None)],
    ],
    ids=["empty", "user-last", "no-calls", "empty-id", "one-missing"],
)
def test_no_ids_are_given_when_only_some_calls_have_one(previous):
    assert _previous_tool_call_ids(previous) is None


def test_a_turn_whose_calls_have_no_ids_gives_an_empty_list():
    """Qwen4's format writes no call IDs, so a parsed turn's calls have none."""
    previous = [{"role": "assistant", "content": "", "tool_calls": [{"type": "function"}] * 2}]
    assert _previous_tool_call_ids(previous) == []


def test_a_renderer_that_sorts_by_call_id_gets_the_ids():
    inner = _Recording(supports_ids=True)
    PrimeRenderer(inner).bridge([1], [2], NEW, previous_messages=[_assistant("a", "b")])
    assert inner.options["previous_tool_call_ids"] == ["a", "b"]


def test_other_renderers_get_no_ids():
    inner = _Recording(supports_ids=False)
    PrimeRenderer(inner).bridge([1], [2], NEW, previous_messages=[_assistant("a", "b")])
    assert "previous_tool_call_ids" not in inner.options


def test_a_renderer_that_sorts_by_call_id_gets_an_empty_list_for_a_turn_without_ids():
    inner = _Recording(supports_ids=True)
    PrimeRenderer(inner).bridge([1], [2], NEW, previous_messages=[_assistant(None, None)])
    assert inner.options["previous_tool_call_ids"] == []
