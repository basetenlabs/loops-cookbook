"""Check that this checkout trains on exactly the data a baseline checkout trains on.

Run it when a change should leave training untouched, such as a performance change on
the sampling, rendering, evidence or scheduling paths:

    LOOPS_EQUIVALENCE_BASELINE=origin/main uv run pytest tests/equivalence

The variable names a git ref, or the path of another checkout. The test captures the
offline scenarios in ``capture.py`` once in the baseline and twice here. It fails if
this checkout disagrees with itself, because then a comparison would prove nothing. It
also fails if any step's rewards, advantages or sampled versions differ from the
baseline's, or if any row the trainer received differs. The failure names the
scenario, the step and the part of the row that differs.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
CAPTURE = Path(__file__).with_name("capture.py")
BASELINE = os.environ.get("LOOPS_EQUIVALENCE_BASELINE")

pytestmark = pytest.mark.skipif(
    not BASELINE, reason="set LOOPS_EQUIVALENCE_BASELINE to a git ref or a checkout to run"
)


def _capture(checkout: Path, out: Path) -> dict[str, Any]:
    """Run ``capture.py`` with ``checkout``'s own environment and code."""
    environment = {key: value for key, value in os.environ.items() if key != "VIRTUAL_ENV"}
    done = subprocess.run(
        ["uv", "run", "--frozen", "--project", str(checkout), "python", str(CAPTURE), str(out)],
        cwd=checkout,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        pytest.fail(f"capture failed in {checkout}:\n{done.stdout[-4000:]}\n{done.stderr[-4000:]}")
    return json.loads(out.read_text())


@pytest.fixture(scope="module")
def baseline(tmp_path_factory) -> dict[str, Any]:
    assert BASELINE
    out = tmp_path_factory.mktemp("baseline") / "capture.json"
    if Path(BASELINE).is_dir():
        return _capture(Path(BASELINE).resolve(), out)
    checkout = tmp_path_factory.mktemp("checkout") / "baseline"
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(checkout), BASELINE],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    try:
        return _capture(checkout, out)
    finally:
        subprocess.run(
            ["git", "worktree", "remove", "--force", str(checkout)],
            cwd=ROOT,
            capture_output=True,
            check=False,
        )


@pytest.fixture(scope="module")
def candidate(tmp_path_factory) -> dict[str, Any]:
    directory = tmp_path_factory.mktemp("candidate")
    first = _capture(ROOT, directory / "first.json")
    second = _capture(ROOT, directory / "second.json")
    differences = _differences(first, second)
    if differences:
        pytest.fail(
            "this checkout does not reproduce its own training data, so a comparison "
            "would prove nothing:\n" + "\n".join(differences[:20])
        )
    return first


def _twin(row: dict[str, Any], unmatched: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Take the changed row's counterpart from ``unmatched``, the closest one first.

    Rows carry no rollout ID, so the counterpart is the row with the same prompt, else
    the same targets, else the same length and actions.
    """

    def same_targets(other: dict[str, Any]) -> bool:
        key = "target_tokens"
        return other["loss_fn_inputs"].get(key) == row["loss_fn_inputs"].get(key)

    for alike in (
        lambda other: other["model_input"] == row["model_input"],
        same_targets,
        lambda other: (other["length"], other["actions"]) == (row["length"], row["actions"]),
    ):
        for index, other in enumerate(unmatched):
            if alike(other):
                return unmatched.pop(index)
    return None


def _differences(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    """Name each scenario, step, statistic and row part that differs."""
    found: list[str] = []
    for name in sorted(expected.keys() | actual.keys()):
        if name not in expected or name not in actual:
            found.append(f"{name}: captured on one side only")
            continue
        steps, other = expected[name]["steps"], actual[name]["steps"]
        if len(steps) != len(other):
            found.append(f"{name}: {len(steps)} steps, then {len(other)}")
        for index, (step, step_other) in enumerate(zip(steps, other)):
            where = f"{name} step {index}"
            for key in sorted((step.keys() | step_other.keys()) - {"rows"}):
                if step.get(key) != step_other.get(key):
                    found.append(f"{where}: {key} {step.get(key)} became {step_other.get(key)}")
            rows, rows_other = step["rows"], step_other["rows"]
            if len(rows) != len(rows_other):
                found.append(f"{where}: {len(rows)} rows, then {len(rows_other)}")
            # Match equal rows one for one, so a row repeated on one side only is a change.
            unmatched = list(rows_other)
            changed = []
            for row in rows:
                if row in unmatched:
                    unmatched.remove(row)
                else:
                    changed.append(row)
            for row in changed:
                twin = _twin(row, unmatched)
                if twin is None:
                    found.append(f"{where}: a row of length {row['length']} has no counterpart")
                    continue
                parts = [
                    part
                    for part in (
                        "model_input",
                        "model_input_spans",
                        "loss_fn_input_spans",
                        "actions",
                        "policies",
                    )
                    if row[part] != twin[part]
                ]
                parts += [
                    f"loss_fn_inputs.{key}"
                    for key in sorted(row["loss_fn_inputs"].keys() | twin["loss_fn_inputs"].keys())
                    if row["loss_fn_inputs"].get(key) != twin["loss_fn_inputs"].get(key)
                ]
                found.append(
                    f"{where}: a row of length {row['length']} differs in "
                    + ", ".join(parts or ["datum"])
                )
            for row in unmatched:
                found.append(f"{where}: a new row of length {row['length']} has no counterpart")
    return found


def test_this_checkout_trains_on_the_baseline_data(baseline, candidate):
    differences = _differences(baseline, candidate)
    assert not differences, "\n".join(
        [f"training data differs from {BASELINE}:", *differences[:50]]
    )
