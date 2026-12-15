"""The Loops transport for SFT, which makes one update per batch and scores validation without gradients.

This module computes negative log-likelihood (NLL) from the per-token logprobs that
Loops returns, for training and validation alike. The NLL is the sum of ``-logprob``
over the trained positions, divided by their count. It is computed the same way
whichever ``loss_aggregation`` the optimizer step uses, so the curve stays comparable
across runs and batch sizes. The SDK's own ``loss`` field is not used. When the SDK
splits a large request, it averages the per-chunk means by datum count, which gives a
different number.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from time import monotonic
from typing import Protocol

import numpy as np
from baseten.loops.models import Datum, ForwardBackwardOutput

from loops_cookbook.sft.config import Config
from loops_cookbook.sft.sequences import IGNORE_INDEX
from loops_cookbook.trainer import (
    LoopsTrainer,
    check_token_normalization,
    token_normalization,
    updated_version,
)

logger = logging.getLogger(__name__)

OPTIMIZER_METRICS = ("grad_norm", "num_tokens", "num_loss_tokens", "tps", "step_seconds")
"""The metrics that Loops reports about an optimizer step and that are worth plotting."""


@dataclass(frozen=True)
class Score:
    """Mean negative log-likelihood over the trained positions of some datums.

    For ``slot_readout``, ``brier``, ``loss`` and ``accuracy`` are populated too, and
    ``ece`` is populated on validation splits.
    """

    nll: float
    trained_tokens: int
    brier: float | None = None
    loss: float | None = None
    accuracy: float | None = None
    ece: float | None = None


@dataclass(frozen=True)
class Update:
    """One optimizer step, as a flat record."""

    step: int
    sequences: int
    tokens: int
    score: Score
    learning_rate: float
    seconds: float
    optimizer: dict[str, float] = field(default_factory=dict[str, float])
    """``OPTIMIZER_METRICS`` Loops returned for the step, verbatim."""


def score(datums: Sequence[Datum], output: ForwardBackwardOutput) -> Score:
    """Compute the token-mean NLL of ``datums`` from Loops' per-datum logprobs.

    Positions with weight 0 come back as null, because no logprob was computed for
    them. ``null * 0`` is not zero in any arithmetic that turns null into NaN, so these
    positions are skipped rather than multiplied away.
    """
    if len(output.loss_fn_outputs) != len(datums):
        raise RuntimeError(
            f"Loops returned {len(output.loss_fn_outputs)} outputs for {len(datums)} datums"
        )
    total, count = 0.0, 0
    for datum, outputs in zip(datums, output.loss_fn_outputs, strict=True):
        weights = datum.loss_fn_inputs["weights"].data
        # The SDK holds a null logprob as NaN.
        logprobs = np.asarray(outputs["logprobs"].data, np.float64)
        if len(logprobs) != len(weights):
            raise ValueError("Loops returned logprobs of the wrong length for a datum")
        trained = logprobs[weights != 0]
        if not np.isfinite(trained).all():
            raise RuntimeError("Loops returned no finite logprob for a trained position")
        total -= float(trained.sum())
        count += len(trained)
    if not count:
        raise ValueError("no trained positions to score")
    return Score(total / count, count)


def score_decision(
    datums: Sequence[Datum],
    output: ForwardBackwardOutput,
    *,
    brier_weight: float,
    with_ece: bool = False,
) -> Score:
    """Score ``slot_readout`` datums from Loops' per-datum slot logprobs.

    Padded slots carry ``target_tokens == -100`` and Loops returns ``0.0`` (not NaN) for
    them, so they are masked out before normalizing the slot distribution.
    """
    if len(output.loss_fn_outputs) != len(datums):
        raise RuntimeError(
            f"Loops returned {len(output.loss_fn_outputs)} outputs for {len(datums)} datums"
        )
    if not datums:
        raise ValueError("no decision datums to score")
    readouts: list[tuple[np.ndarray, np.ndarray]] = []
    for datum, outputs in zip(datums, output.loss_fn_outputs, strict=True):
        targets = np.asarray(datum.loss_fn_inputs["target_tokens"].data, dtype=np.int64).reshape(-1)
        weights = np.asarray(datum.loss_fn_inputs["weights"].data, dtype=np.float64).reshape(-1)
        raw = np.asarray(outputs["logprobs"].data, dtype=np.float64).reshape(-1)
        if len(raw) != len(targets) or len(raw) != len(weights):
            raise ValueError("Loops returned slot logprobs of the wrong length for a datum")
        valid = targets != IGNORE_INDEX
        if not valid.any():
            raise ValueError("decision datum has no valid option slots")
        readouts.append((raw[valid], weights[valid]))
    return score_readouts(readouts, brier_weight=brier_weight, with_ece=with_ece)


def score_readouts(
    readouts: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    brier_weight: float,
    with_ece: bool = False,
) -> Score:
    """Score decision rows from each row's option logprobs and target distribution.

    Each readout is ``(option logprobs, target)``, aligned by option. The logprobs need
    not be normalized over the options, because they are renormalized here. The trainer
    and a sampler readout are scored by this one function, so their numbers compare.
    """
    if not readouts:
        raise ValueError("no decision rows to score")
    ce_total = 0.0
    brier_total = 0.0
    correct_total = 0.0
    confidences: list[float] = []
    corrects: list[float] = []
    for slot_lp, target in readouts:
        if len(slot_lp) != len(target) or not len(target):
            raise ValueError("a decision readout needs one logprob per target option")
        if not np.isfinite(target).all():
            raise ValueError("a decision readout has non-finite target weights")
        if not np.isfinite(slot_lp).all():
            raise RuntimeError("a decision readout has no finite logprob for an option")
        log_probs = slot_lp - _logsumexp(slot_lp)
        probs = np.exp(log_probs)
        ce_total -= float(np.dot(target, log_probs))
        brier_total += float(np.sum((probs - target) ** 2))
        predicted = int(np.argmax(probs))
        hit = 1.0 if target[predicted] == float(np.max(target)) else 0.0
        correct_total += hit
        if with_ece:
            confidences.append(float(probs[predicted]))
            corrects.append(hit)
    count = len(readouts)
    mean_nll = ce_total / count
    mean_brier = brier_total / count
    mean_loss = mean_nll + brier_weight * mean_brier
    accuracy = correct_total / count
    ece = expected_calibration_error(confidences, corrects) if with_ece else None
    return Score(
        nll=mean_nll,
        trained_tokens=count,
        brier=mean_brier,
        loss=mean_loss,
        accuracy=accuracy,
        ece=ece,
    )


def expected_calibration_error(
    confidences: Sequence[float],
    correct: Sequence[float],
    *,
    bins: int = 10,
) -> float:
    """Equal-width Expected Calibration Error over ``[0, 1]``."""
    count = len(confidences)
    if count != len(correct):
        raise ValueError("confidences and correct must have the same length")
    if count == 0:
        return 0.0
    bin_counts = [0] * bins
    bin_conf = [0.0] * bins
    bin_acc = [0.0] * bins
    for confidence, hit in zip(confidences, correct, strict=True):
        clamped = min(max(confidence, 0.0), 1.0)
        bucket = min(int(clamped * bins), bins - 1)
        bin_counts[bucket] += 1
        bin_conf[bucket] += clamped
        bin_acc[bucket] += hit
    total = 0.0
    for n, conf_sum, acc_sum in zip(bin_counts, bin_conf, bin_acc, strict=True):
        if n:
            total += (n / count) * abs(acc_sum / n - conf_sum / n)
    return total


def _logsumexp(values: np.ndarray) -> float:
    peak = float(np.max(values))
    return peak + float(np.log(np.sum(np.exp(values - peak))))


class TrainerPort(Protocol):
    """What a run asks of its trainer. ``Trainer`` below is the Loops implementation."""

    @property
    def run_id(self) -> str | None: ...

    @property
    def base_checkpoint(self) -> str | None: ...

    async def start(self) -> None: ...

    async def update(self, step: int, datums: Sequence[Datum], learning_rate: float) -> Update: ...

    async def evaluate(self, datums: Sequence[Datum]) -> Score: ...

    async def checkpoint(
        self, step: int, *, final: bool = False
    ) -> tuple[str | None, str | None]: ...

    async def checkpoint_state_only(self, step: int) -> str | None: ...

    async def run_ended(self) -> str | None: ...

    async def close(self) -> None: ...


class Trainer(LoopsTrainer):
    """A LoRA trainer with no sampler, because SFT trains on fixed data and serves nothing."""

    use_case = "sft"

    def __init__(
        self,
        config: Config,
        resume_from: str | None = None,
        *,
        base_checkpoint: str | None = None,
    ) -> None:
        """Configure the trainer from ``config``.

        ``resume_from`` is the remote trainer state that a checkpoint manifest names. A
        fresh run starts from the weights that ``[training] init_from`` names, if any.
        ``base_checkpoint`` is the base checkpoint that the manifest recorded.
        """
        super().__init__(
            model=config.model,
            compute=config.compute,
            output=config.output,
            resume_from=resume_from,
            init_from=config.training.init_from,
            init_from_optimizer=config.training.init_from_optimizer,
            base_checkpoint=base_checkpoint,
        )
        self._training = config.training

    async def start(self) -> None:
        """Provision the trainer, then restore a resume's state or load a fresh run's starting weights."""
        await self._provision(with_sampler=False, seed=self._training.seed)
        await self._restore()

    async def update(self, step: int, datums: Sequence[Datum], learning_rate: float) -> Update:
        """Accumulate the whole batch, then step the optimizer once over it."""
        client = self._require_client()
        started = monotonic()
        if self._training.loss == "slot_readout":
            assert self._training.brier_weight is not None
            loss_fn_config = {
                "brier_weight": self._training.brier_weight,
                **token_normalization(True),
            }
            result = await (
                await client.forward_backward_async(list(datums), "slot_readout", loss_fn_config)
            ).result_async()
            check_token_normalization(result.metrics, True)
            measured = score_decision(
                datums, result, brier_weight=self._training.brier_weight, with_ece=False
            )
        else:
            averaged = self._training.loss_aggregation == "token_mean"
            result = await (
                await client.forward_backward_async(
                    list(datums), "cross_entropy", token_normalization(averaged)
                )
            ).result_async()
            check_token_normalization(result.metrics, averaged)
            measured = score(datums, result)
        self._applying()
        optimizer = await client.optim_step_async(self._training.adam_params(learning_rate))
        result = await optimizer.result_async()
        reported = result.metrics or {}
        # The update is recorded so that a failing run, on its way out, can tell whether
        # the trainer still holds it.
        self._applied(step, await updated_version(client, result))
        return Update(
            step=step,
            sequences=len(datums),
            tokens=sum(datum.model_input.length for datum in datums),
            score=measured,
            learning_rate=learning_rate,
            seconds=monotonic() - started,
            optimizer={
                name: float(reported[name])
                for name in OPTIMIZER_METRICS
                if isinstance(reported.get(name), (int, float)) and math.isfinite(reported[name])
            },
        )

    async def evaluate(self, datums: Sequence[Datum]) -> Score:
        """Score ``datums`` with the current weights, leaving no gradient behind."""
        client = self._require_client()
        if self._training.loss == "slot_readout":
            assert self._training.brier_weight is not None
            loss_fn_config = {
                "brier_weight": self._training.brier_weight,
                **token_normalization(True),
            }
            result = await (
                await client.forward_async(list(datums), "slot_readout", loss_fn_config)
            ).result_async()
            check_token_normalization(result.metrics, True)
            return score_decision(
                datums, result, brier_weight=self._training.brier_weight, with_ece=True
            )
        result = await (await client.forward_async(list(datums), "cross_entropy")).result_async()
        return score(datums, result)

    async def checkpoint(self, step: int, *, final: bool = False) -> tuple[str | None, str | None]:
        """Save step ``step`` when the checkpoint cadences or ``final`` call for it.

        Return ``(sampler weights name, trainer state path)``.
        """
        name, state_path, _ = await self._checkpoint(step, final=final)
        return name, state_path
