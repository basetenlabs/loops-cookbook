"""Placeholder runs shared by the GLM and DeepSeek renderer extensions."""

from collections.abc import Sequence
from typing import cast

from loops_cookbook.llm.renderer_extensions.placeholders import placeholder_runs


class TextOnlyTokens:
    """Fail if a no-image prompt is read token by token instead of searched natively."""

    def index(self, token: object, start: int = 0) -> int:
        raise ValueError(token)

    def __len__(self) -> int:
        return 0

    def __getitem__(self, index: int) -> int:
        raise AssertionError("a text-only prompt was scanned token by token")


def test_a_text_only_prompt_does_not_read_each_token_in_python():
    ids = cast(Sequence[int], TextOnlyTokens())
    assert placeholder_runs(ids, 7) == []


def test_runs_cover_adjacent_and_separate_placeholders():
    ranges = placeholder_runs([1, 7, 7, 2, 7, 3], 7)
    assert [(item.offset, item.length) for item in ranges] == [(1, 2), (4, 1)]


class ReadTokens(list[int]):
    """A list whose native search reads nothing in Python, and records each indexed read."""

    def __init__(self, values: list[int]):
        super().__init__(values)
        self.read: list[int] = []

    def __getitem__(self, index):  # type: ignore[override]
        self.read.append(index)
        return super().__getitem__(index)


def test_text_between_image_runs_is_not_read_token_by_token():
    ids = ReadTokens([*[1] * 1000, 7, 7, *[2] * 1000, 7, *[3] * 1000])
    ranges = placeholder_runs(ids, 7)
    assert [(item.offset, item.length) for item in ranges] == [(1000, 2), (2002, 1)]
    assert ids.read == [1001, 1002, 2003]
