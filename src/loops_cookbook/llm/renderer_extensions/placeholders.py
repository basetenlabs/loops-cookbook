"""Locate multimodal placeholder runs without scanning text in Python."""

from collections.abc import Sequence

from renderers.base import PlaceholderRange


def placeholder_runs(ids: Sequence[int], token: int) -> list[PlaceholderRange]:
    """Return every maximal run of ``token``.

    ``index`` finds each run in native code, so the text between runs, and a prompt with
    no run at all, is never walked in Python.
    """
    ranges: list[PlaceholderRange] = []
    end = len(ids)
    at = 0
    while True:
        try:
            start = ids.index(token, at)
        except ValueError:
            return ranges
        at = start + 1
        while at < end and ids[at] == token:
            at += 1
        ranges.append(PlaceholderRange(offset=start, length=at - start))
