"""Train fixed offline scenarios and write a digest of everything that reached the trainer.

Run it inside the checkout whose code you want to capture:

    uv run python tests/equivalence/capture.py OUT.json

``test_training_equivalence.py`` runs it in a baseline checkout and in this one, and
compares the two files. The program imports only what both checkouts share, so it can
run in an older checkout as it is.

Each scenario trains with the deterministic baseline model in
``tests/fixtures/offline``. Its sampler's reply depends only on the rollout, the call's
index within the rollout and the policy version. So two checkouts that build the same
training data write the same file, however their tasks interleave.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path.cwd()
for directory in (
    "tests",
    "tests/fixtures/offline",
    "patterns/custom_runtime/in_process_direct",
    "patterns/custom_runtime/in_process_openai_http",
    "examples/async_scheduling",
):
    sys.path.insert(0, str(ROOT / directory))

from baseline_model import END, BaselineSampler, BaselineTrainer, _digest
from support.builders import task_file
from support.offline_run import offline_config, train_offline

TASKS = [
    {"name": "b", "instruction": "Say B", "answer": "B"},
    {"name": "c", "instruction": "Say C", "answer": "C"},
]
# Token IDs the baseline renderer parses as nothing, so a reply can be long and still
# answer with one letter.
FILLER = range(1000, 1200)
# Logprobs whose bits a lossy copy would change: a negative zero, subnormals, and values
# with no short decimal form. The trainer receives float32, where only -1e-42 stays a
# subnormal, and -5e-324 and -1e-300 check the float64 evidence before it.
ODD_LOGPROBS = (-0.0, -5e-324, -1 / 3, -2.718281828459045, -1e-300, -1e-42, -123.456789)


class LongSampler(BaselineSampler):
    """The baseline sampler, with a long reply of filler tokens before the letter."""

    def __init__(self, policy_version, lengths: tuple[int, int]):
        super().__init__(policy_version)
        self._lengths = lengths

    async def sample_async(self, prompt, **kwargs):
        result = await super().sample_async(prompt, **kwargs)
        (sequence,) = result.sequences
        letter = sequence.tokens[0]
        value = _digest(*sequence.logprobs, result.policy_version)
        low, high = self._lengths
        length = low + value % (high - low)
        filler = [FILLER[(value >> (i % 64)) % len(FILLER)] for i in range(length)]
        logprobs = [ODD_LOGPROBS[(value + i) % len(ODD_LOGPROBS)] for i in range(length)]
        sequence.tokens = [*filler, letter, END]
        sequence.logprobs = [*logprobs, *sequence.logprobs]
        if "score_centering_top_k" in kwargs:
            # Each rollout makes one call. Only the prefix of its ID varies between runs.
            sequence.sequence_id = kwargs["rollout_id"].split(":", 1)[1]
        return result


class RecordingTrainer(BaselineTrainer):
    """The baseline trainer, keeping every step's rows instead of only the last."""

    def __init__(self, lengths: tuple[int, int] | None = None):
        super().__init__()
        if lengths is not None:
            self.sampler = LongSampler(lambda: self.policy_version, lengths)
        self.recorded: list[list[Any]] = []

    async def accumulate(self, rows):
        await super().accumulate(rows)
        self.recorded.append(list(rows))


def _hash(value: Any) -> str:
    if hasattr(value, "model_dump_json"):
        value = value.model_dump_json()
    elif not isinstance(value, str):
        value = json.dumps(value, sort_keys=True, default=str)
    return sha256(value.encode()).hexdigest()[:16]


def _row(row: Any) -> dict[str, Any]:
    """A row as the trainer receives it, one digest per part, so a diff names the part."""
    datum = row.datum
    return {
        "datum": _hash(datum),
        "model_input": _hash(datum.model_input),
        "length": datum.model_input.length,
        "loss_fn_inputs": {name: _hash(value) for name, value in datum.loss_fn_inputs.items()},
        "model_input_spans": _hash(datum.model_input_spans),
        "loss_fn_input_spans": _hash(datum.loss_fn_input_spans),
        "actions": [list(action) for action in row.actions],
        "policies": list(row.policies),
    }


SCENARIOS: dict[str, dict[str, Any]] = {
    "direct_sync": {
        "config": "patterns/custom_runtime/in_process_direct/train.toml",
        "overrides": {"training.max_steps": 3},
    },
    "openai_http_sync": {
        "config": "patterns/custom_runtime/in_process_openai_http/train.toml",
        "overrides": {"training.max_steps": 3},
    },
    "direct_async": {
        "config": "examples/async_scheduling/train.toml",
        "overrides": {"training.max_steps": 4},
    },
    "score_centered_cispo": {
        "config": "patterns/custom_runtime/in_process_direct/train.toml",
        "overrides": {
            "training.max_steps": 3,
            "training.loss_fn": "score_centered_cispo",
            "training.loss_fn_config": {"kl_coeff": 0.01},
            "sampling.max_generation_tokens": 4096,
            "model.max_seq_len": 5120,
        },
        "lengths": (1024, 2048),
    },
    "long_completions_async": {
        "config": "examples/async_scheduling/train.toml",
        "overrides": {
            "training.max_steps": 3,
            "sampling.max_generation_tokens": 40_000,
            "model.max_seq_len": 41_000,
        },
        "lengths": (20_000, 30_000),
    },
}


async def capture(name: str, scenario: dict[str, Any], tmp: Path) -> dict[str, Any]:
    tasks = task_file(tmp, TASKS)
    overrides = {"rollout_runtime.files": {"tasks": str(tasks)}, **scenario["overrides"]}
    config = offline_config(ROOT / scenario["config"], tmp, overrides)
    trainer = RecordingTrainer(scenario.get("lengths"))
    outcome, trainer, _ = await train_offline(config, trainer=trainer, timeout=600)
    if not outcome.ok:
        raise RuntimeError(f"{name} did not train: {outcome}")
    if config.training.score_centered:
        for rows in trainer.recorded:
            assert rows and all(
                row.routed and "kl_weights" in row.datum.loss_fn_inputs for row in rows
            )
    return {
        "steps": [
            {
                **stats,
                # Row order follows grading completion, which is timing.
                "rows": sorted(
                    (_row(row) for row in rows),
                    key=lambda row: (row["datum"], row["actions"], row["policies"]),
                ),
            }
            for stats, rows in zip(trainer.steps, trainer.recorded, strict=True)
        ]
    }


async def main(out: Path, only: list[str]) -> None:
    result = {}
    for name, scenario in SCENARIOS.items():
        if only and name not in only:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            result[name] = await capture(name, scenario, Path(tmp))
    out.write_text(json.dumps(result, indent=1, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--only", nargs="*", default=[], choices=sorted(SCENARIOS))
    args = parser.parse_args()
    asyncio.run(main(args.out, args.only))
    print(SimpleNamespace(written=str(args.out)))
