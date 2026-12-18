"""Check that admission never leaves an admissible attempt waiting.

Load this plugin when a change touches start admission, such as ``RunCapacity`` or the
pipeline's ``target`` and ``order``:

    uv run pytest -p tests.equivalence.admission_shadow tests/unit tests/patterns

The broker serves its waiting queue only when an admission input changes. Other events
call ``RunCapacity._pressure_changed``, which skips the queue pass. At every skipped
pass, the plugin runs the full pass without admitting anyone. It records a violation if
that pass would have admitted an attempt.

The pipeline also caches whether there is room for another group. At every read of a
cached answer, the plugin computes the answer again from the pipeline's state. It
records a violation if the two differ.

A test that records a violation fails, and the message names the check and the attempt
or group. The terminal summary counts the checks the run made.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from typing import Any

import pytest

from loops_cookbook.rl.pipeline import Pipeline
from loops_cookbook.runtime.capacity import Phase, RunCapacity

_violations: list[str] = []
_counts: Counter[str] = Counter()


def _admissible(capacity: RunCapacity) -> str | None:
    """Return the first waiting attempt a queue pass would admit now, without admitting it.

    Until the pass admits someone, nothing it reads changes. So the pass admits somebody
    exactly when some waiting attempt fits, and that attempt is the first in order.
    """
    queue: dict[str, Any] = capacity._queue  # pyright: ignore[reportPrivateUsage]
    admission = capacity._admission  # pyright: ignore[reportPrivateUsage]
    active = len(capacity._active)  # pyright: ignore[reportPrivateUsage]
    limit = capacity._limits[Phase.SAMPLING]  # pyright: ignore[reportPrivateUsage]
    prestart = capacity._prestart  # pyright: ignore[reportPrivateUsage]
    for attempt_id, (state, admitted) in queue.items():
        if admitted.done():
            continue
        target = admission.target(state.identity.group_id)
        if active < target + (prestart if target >= limit else 0):
            return f"{attempt_id} of group {state.identity.group_id}"
    return None


def _skipped_pass(original: Any) -> Any:
    def checked(self: RunCapacity) -> None:
        _counts["skipped queue passes"] += 1
        waiting = _admissible(self)
        if waiting is not None:
            _violations.append(f"a skipped queue pass would have admitted {waiting}")
        original(self)

    return checked


def _cached_room(original: Any) -> Any:
    def checked(self: Pipeline) -> bool:
        cached = self._room_cache  # pyright: ignore[reportPrivateUsage]
        if cached is None:
            return original(self)
        _counts["cached room answers"] += 1
        self._room_cache = None  # pyright: ignore[reportPrivateUsage]
        fresh = original(self)
        self._room_cache = cached  # pyright: ignore[reportPrivateUsage]
        if fresh != cached:
            _violations.append(f"the cached room answer was {cached}, and the state says {fresh}")
        return cached

    return checked


@pytest.fixture(autouse=True)
def _admission_shadow(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run the checks during each test, and fail the test on a violation."""
    _violations.clear()
    monkeypatch.setattr(
        RunCapacity,
        "_pressure_changed",
        _skipped_pass(RunCapacity._pressure_changed),  # pyright: ignore[reportPrivateUsage]
    )
    monkeypatch.setattr(Pipeline, "_room", _cached_room(Pipeline._room))  # pyright: ignore[reportPrivateUsage]
    yield
    found = list(_violations)
    _violations.clear()
    assert not found, "admission checks failed:\n" + "\n".join(found[:20])


def pytest_terminal_summary(terminalreporter: Any) -> None:
    terminalreporter.write_sep("-", "admission shadow")
    for name in sorted(_counts):
        terminalreporter.write_line(f"{name} checked: {_counts[name]}")
