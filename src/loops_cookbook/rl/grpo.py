"""Group-centered advantages and token-exact Loops training rows.

The advantage is ``reward - mean(group rewards)``. It isn't divided by the group's
standard deviation.

A row also carries the sampling settings of its trainable generations, when any of them
sampled with a temperature other than 1 or with a cut-off. The sampler reports each
logprob after its temperature and cut-offs, renormalized over the tokens that survive.
The trainer scores at temperature 1 over the full vocabulary unless each datum names
the same settings. Without them, every importance ratio is biased.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import fmean

import numpy as np
from baseten.loops import PromptProvenanceSpan, SampledProvenanceSpan
from baseten.loops.models import Datum, EncodedTextChunk, TensorData

from loops_cookbook.evidence import (
    Rollout,
    Sample,
    TrajectoryError,
    logprob_array,
    token_array,
)
from loops_cookbook.rl.slices import Sliced, whole

IGNORE_INDEX = -100
"""The target at an image position, which has no token to predict."""


@dataclass(frozen=True, slots=True)
class SamplingInputs:
    """The settings a generation was sampled with, in the form the trainer rescores it.

    They match the sampler's ``SamplingParams``, except that no top-k cut-off is 0 here,
    not -1. The default is neutral, meaning temperature 1 and no cut-off.
    """

    temperature: float = 1.0
    min_p: float = 0.0
    top_k: int = 0
    top_p: float = 1.0

    @classmethod
    def of(cls, sample: Sample) -> SamplingInputs:
        """Return the settings ``sample`` was sampled with."""
        # The sampler keeps every token when top_k is 0 or below.
        return cls(
            temperature=sample.temperature,
            min_p=sample.min_p,
            top_k=max(sample.top_k, 0),
            top_p=sample.top_p,
        )

    def loss_inputs(self) -> dict[str, float]:
        """Return each setting under the name of the trainer's loss input for it."""
        return {
            # A greedy generation has no distribution to match. At its temperature of 0,
            # the trainer would divide its logits by almost 0. At 1, the ratio stays bounded.
            "temperatures": float(self.temperature) if self.temperature > 0 else 1.0,
            "min_p": float(self.min_p),
            "top_k": float(self.top_k),
            "top_p": float(self.top_p),
        }


NEUTRAL_LOSS_INPUTS: Mapping[str, float] = SamplingInputs().loss_inputs()
"""Each sampling loss input a built-in loss takes, and its neutral value.

A row holds the neutral value at every position that isn't an action. Loops refuses a
request in which some datums carry an input and others don't, so a batch carries each
input on every row or on none, as ``normalize_sampling_inputs`` makes it.
"""


# Rows are weak-referenceable so that a run can check a step's rows are freed once sent.
@dataclass(frozen=True, slots=True, weakref_slot=True)
class TrainingRow:
    """A Loops datum and the positions it trains.

    The datum's targets are the next token at every text position, including prompt
    and environment tokens. Token provenance checks each target against the sampler's
    record, so no target can be masked out by its ID. Only ``actions`` says which
    positions are the agent's own, which are the ones a recipe trains.
    """

    datum: Datum
    actions: tuple[tuple[int, int], ...]
    """Half-open target ranges, ascending and disjoint, one per trainable generation."""
    policies: tuple[int, ...]
    """The policy version that sampled each of ``actions``, in the same order."""

    def __post_init__(self) -> None:
        if len(self.policies) != len(self.actions):
            raise ValueError("a row needs one policy version per action")

    @property
    def trained_positions(self) -> int:
        return sum(stop - start for start, stop in self.actions)

    @property
    def routed(self) -> bool:
        """Whether the datum names the recorded samples its tokens came from."""
        return self.datum.model_input_spans is not None

    def with_datum(self, datum: Datum) -> TrainingRow:
        return TrainingRow(datum, self.actions, self.policies)


def advantages(rewards: list[float]) -> list[float]:
    if not all(isfinite(reward) for reward in rewards):
        raise TrajectoryError("rewards must be finite")
    mean = fmean(rewards) if rewards else 0.0
    return [reward - mean for reward in rewards]


def build_rows(
    trajectory: Rollout,
    advantage: float,
    chains: Sequence[Sequence[Sample]] | None = None,
) -> list[TrainingRow]:
    """Build one row for each chain that has a trainable generation.

    ``chains`` are the trajectory's own ``chains``, when the caller has already
    computed them.
    """
    return whole(build_rows_in_slices(trajectory, advantage, chains))


def build_rows_in_slices(
    trajectory: Rollout,
    advantage: float,
    chains: Sequence[Sequence[Sample]] | None = None,
) -> Sliced[list[TrainingRow]]:
    """Run ``build_rows``, pausing after each chain.

    Each row of a forked rollout is a pass over a full-length sequence, so many long
    chains are too much for one unit.
    """
    if not isfinite(advantage):
        raise TrajectoryError("advantage must be finite")
    with np.errstate(over="ignore"):
        if not np.isfinite(np.float32(advantage)):
            raise TrajectoryError("advantage must be finite in float32")
    parts = trajectory.chains if chains is None else chains
    if not parts:
        raise TrajectoryError(f"rollout {trajectory.identity.rollout_id} has no samples")
    result = []
    for chain in parts:
        if not any(sample.trainable for sample in chain):
            continue
        result.append(_row(chain, advantage))
        yield
    if not result:
        raise TrajectoryError("rollout contains no trainable generations")
    return result


def _row(chain: Sequence[Sample], advantage: float) -> TrainingRow:
    last = chain[-1]
    # The final sampled token is a target, never an input. Images live only in the
    # prompt, so trimming a completion token never cuts a chunk.
    length = len(last.prompt_ids) + len(last.completion_ids) - 1
    # The row is built from the compact evidence for this row alone, as the arrays that
    # the SDK holds. No per-token Python list is made.
    prompt = last.prompt_input
    model_input = prompt
    if len(last.completion_ids) > 1:
        model_input = model_input.append(
            EncodedTextChunk(tokens=token_array(last.completion_ids[:-1]))
        )
    # This is the next token at every position. An image position has none.
    sequence = np.empty(length + 1, np.int64)
    position = 0
    for chunk in prompt.chunks:
        stop = position + chunk.length
        sequence[position:stop] = (
            chunk.tokens if isinstance(chunk, EncodedTextChunk) else IGNORE_INDEX
        )
        position = stop
    sequence[position:] = token_array(last.completion_ids)
    targets = sequence[1:]
    weights = np.zeros(length, np.float32)
    logprobs = np.zeros(length, np.float32)
    # A sampling input is built only once a generation needs it, so a chain sampled at
    # temperature 1 with no cut-off costs nothing extra.
    sampling: dict[str, np.ndarray] = {}
    actions = []
    policies = []
    # Write each generation's positions a slice at a time, not a token at a time. A
    # chain's generations are prefixes of its last, so they fit.
    for sample in chain:
        if not sample.trainable:
            continue
        start = len(sample.prompt_ids) - 1
        stop = start + len(sample.completion_ids)
        if stop > length:
            raise TrajectoryError("a chain's generations must be prefixes of its last")
        # An action's target is what it sampled, whatever chunk the last prompt holds there.
        targets[start:stop] = token_array(sample.completion_ids)
        weights[start:stop] = advantage
        logprobs[start:stop] = logprob_array(sample.logprobs)
        for name, value in SamplingInputs.of(sample).loss_inputs().items():
            if value != NEUTRAL_LOSS_INPUTS[name]:
                column = sampling.get(name)
                if column is None:
                    column = sampling[name] = np.full(length, NEUTRAL_LOSS_INPUTS[name], np.float32)
                column[start:stop] = value
        actions.append((start, stop))
        policies.append(sample.policy_version)
    datum = Datum(
        model_input=model_input,
        loss_fn_inputs={
            "target_tokens": TensorData(data=targets, dtype="int64", shape=[length]),
            "advantages": TensorData(data=weights, dtype="float32", shape=[length]),
            "logprobs": TensorData(data=logprobs, dtype="float32", shape=[length]),
            **{
                name: TensorData(data=values, dtype="float32", shape=[length])
                for name, values in sampling.items()
            },
        },
    )
    spans = chain_provenance(chain)
    if spans is not None:
        datum = datum.with_provenance(model_input=spans[0], loss_fn_inputs=spans[1])
    return TrainingRow(datum, tuple(actions), tuple(policies))


type Spans = list[PromptProvenanceSpan | SampledProvenanceSpan]


def chain_provenance(chain: Sequence[Sample]) -> tuple[Spans, Spans] | None:
    """Return where each of a chain row's inputs and targets was sampled.

    It returns ``None`` when a generation in the chain was not recorded.

    Every position names the earliest record that holds it as the sampler saw it. A
    generation's own tokens are its sampled tokens, except its last token, which the
    sampler never ran forward. As an input, that token comes from the next generation's
    prompt, and so do the environment's tokens between the two. Targets are the same
    sequence shifted one position on, so a generation's sampled tokens are all its own.
    """
    if any(sample.sequence_id is None for sample in chain):
        return None
    inputs: Spans = []
    targets: Spans = []
    input_end, target_end = 0, 1
    for sample in chain:
        sid = sample.sequence_id
        assert sid is not None
        prompt, completion = len(sample.prompt_ids), len(sample.completion_ids)
        if prompt > input_end:
            inputs.append(
                PromptProvenanceSpan(sequence_id=sid, offset=input_end, length=prompt - input_end)
            )
        if completion > 1:
            inputs.append(SampledProvenanceSpan(sequence_id=sid, length=completion - 1))
        if prompt > target_end:
            targets.append(
                PromptProvenanceSpan(sequence_id=sid, offset=target_end, length=prompt - target_end)
            )
        targets.append(SampledProvenanceSpan(sequence_id=sid, length=completion))
        input_end, target_end = prompt + completion - 1, prompt + completion
    return inputs, targets


def recorded(chain: Sequence[Sample]) -> bool:
    """Return whether the sampler recorded every generation in a chain."""
    return all(sample.sequence_id is not None for sample in chain)


def trains_with_scores(rollout: Rollout) -> bool:
    """Return whether score-centered REINFORCE can train on any of a rollout's rows.

    The loss reads the sampler's record of every generation in a row, so a row with an
    unrecorded generation can't train. A rollout with no row left is a baseline only,
    like a rollout whose agent discarded every generation.
    """
    if not rollout.trains:
        return False
    if all(sample.sequence_id is not None for sample in rollout.samples):
        return True
    return any(
        recorded(chain) and any(sample.trainable for sample in chain) for chain in rollout.chains
    )


def with_score_centering_inputs(
    row: TrainingRow, chain: Sequence[Sample], *, kl_weights: bool
) -> TrainingRow:
    """Add what score-centered REINFORCE reads to the row that ``chain`` built.

    The trainer checks the logprobs at every sampled target against the sampler's
    record, including the targets of generations that don't train. So each of the
    chain's generations gets its sampler logprobs, and only the actions keep an
    advantage. With a KL penalty, the trainer also needs ``kl_weights``. The loss sums
    over tokens and the advantages are unscaled, so each action weighs 1 and every other
    target weighs 0.
    """
    # The sampling inputs stay as _row wrote them, neutral off the actions. The trainer
    # compares an untrained generation's logprobs with its record as plain numbers, and
    # with no advantage and no KL weight that position never enters the loss.
    inputs = row.datum.loss_fn_inputs
    length = len(inputs["target_tokens"].data)
    logprobs = inputs["logprobs"].data.copy()
    for sample in chain:
        start = len(sample.prompt_ids) - 1
        logprobs[start : start + len(sample.completion_ids)] = logprob_array(sample.logprobs)
    added = {"logprobs": TensorData(data=logprobs, dtype="float32", shape=[length])}
    if kl_weights:
        weights = np.zeros(length, np.float32)
        for start, stop in row.actions:
            weights[start:stop] = 1.0
        added["kl_weights"] = TensorData(data=weights, dtype="float32", shape=[length])
    return row.with_datum(row.datum.model_copy(update={"loss_fn_inputs": {**inputs, **added}}))


def without_provenance(row: TrainingRow) -> TrainingRow:
    if not row.routed:
        return row
    return row.with_datum(
        row.datum.model_copy(update={"model_input_spans": None, "loss_fn_input_spans": None})
    )


def normalize_batch_provenance(
    rows: list[TrainingRow], *, enabled: bool = True
) -> list[TrainingRow]:
    """Replay the complete optimizer batch, or train all of it without replay.

    The trainer refuses a request that mixes the two.
    """
    if enabled and all(row.routed for row in rows):
        return rows
    return [without_provenance(row) for row in rows]


def normalize_sampling_inputs(
    rows: list[TrainingRow], *, enabled: bool = True
) -> list[TrainingRow]:
    """Give every row of a batch the same sampling inputs, or strip them all.

    Loops refuses a request in which some datums carry a sampling input and others
    don't. So when any row carries one, each row that lacks it gets it, neutral at
    every position. The SDK may split the batch into several requests, and every one of
    them then holds the rule too. With ``enabled`` false, every row loses its sampling
    inputs.
    """
    return whole(normalize_sampling_inputs_in_slices(rows, enabled=enabled))


def normalize_sampling_inputs_in_slices(
    rows: list[TrainingRow], *, enabled: bool = True
) -> Sliced[list[TrainingRow]]:
    """Run ``normalize_sampling_inputs``, pausing after each row it changes."""
    names = [
        name
        for name in NEUTRAL_LOSS_INPUTS
        if any(name in row.datum.loss_fn_inputs for row in rows)
    ]
    if not names:
        return rows
    result = []
    for row in rows:
        inputs = row.datum.loss_fn_inputs
        if enabled and all(name in inputs for name in names):
            result.append(row)
            continue
        length = len(inputs["target_tokens"].data)
        update = {name: value for name, value in inputs.items() if name not in NEUTRAL_LOSS_INPUTS}
        if enabled:
            for name in names:
                if name not in inputs:
                    neutral = np.full(length, NEUTRAL_LOSS_INPUTS[name], np.float32)
                    update[name] = TensorData(data=neutral, dtype="float32", shape=[length])
                else:
                    update[name] = inputs[name]
        result.append(row.with_datum(row.datum.model_copy(update={"loss_fn_inputs": update})))
        yield
    return result
