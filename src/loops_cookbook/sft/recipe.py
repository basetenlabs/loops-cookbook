"""The composition root for an SFT ``loops run``, which joins an SFT run to the standard telemetry.

``train`` builds the renderer first, off the event loop, so a renderer that cannot be
built fails before the run starts. ``assemble`` builds the trainer, which restores a
resume's state, and hands the renderer and the trainer to ``Run``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from loops_cookbook.cancellation import see_through
from loops_cookbook.cli import ConfigSource
from loops_cookbook.llm.factory import load_tokenizer
from loops_cookbook.run_record import finished, finished_message
from loops_cookbook.settings import recorded_base_checkpoint
from loops_cookbook.sft.config import Config
from loops_cookbook.sft.decision import DecisionSequence
from loops_cookbook.sft.run import (
    AnyRenderer,
    AnySequence,
    Manifest,
    Outcome,
    Plan,
    Run,
    check_resume,
    prepare,
    renderer_for,
)
from loops_cookbook.sft.trainer import Trainer, TrainerPort
from loops_cookbook.telemetry import telemetry
from loops_cookbook.threads import in_thread
from loops_cookbook.trainer import check_served_model


@dataclass(frozen=True)
class CheckReport:
    """The training plan, and the first sequence's trained text, which shows its targets."""

    plan: Plan
    preview: tuple[str, ...]
    resume: Manifest | None = None
    """The manifest a resume continues from, checked against the plan."""
    model_check: str | None = None
    """Whether Loops serves the configured base model at ``max_seq_len``."""

    def describe(self) -> list[str]:
        """Return the human-readable report that `loops check` prints."""
        resume, schedule = self.resume, self.plan.schedule
        return [
            *([self.model_check] if self.model_check else []),
            *self.plan.describe(),
            *(
                [f"Resume: {resume.run_directory} at step {resume.next_step}; checked"]
                if resume
                else []
            ),
            *(
                [
                    "Resume: "
                    + finished_message(
                        schedule.total_steps,
                        schedule.bound,
                        schedule.more(resume.trainer_state_path),
                    )
                ]
                if resume and finished(resume.next_step, schedule.total_steps)
                else []
            ),
            *self.preview,
            "Configuration and data checked; no Loops trainer launched.",
        ]


async def check(config: Config, *, load: Callable[[str], Any] = load_tokenizer) -> CheckReport:
    """Validate and render the data without starting a trainer or printing a report.

    ``load`` loads the tokenizer that decodes a tokens dataset's preview. A resume is
    held to what its run trained, as ``loops run`` holds it. A cancellation stops
    between preparation stages and rows, then waits for active workers.
    """
    model_check = await check_served_model(
        config.model, serverless=config.compute.scope == "serverless", use_case="sft"
    )
    try:
        resume = Manifest.resume_from(config.training.resume_from)
        if resume is not None:
            recorded_base_checkpoint(config.model.base_checkpoint, resume.base_checkpoint)
        planned = await prepare(config)
        if resume is not None:
            check_resume(resume, planned.digest, planned.schedule)
        if planned.renderer is not None:
            decode, note = planned.renderer.detokenize, ()
        else:
            # Loading a tokenizer may download it, so the load also stays off the event loop.
            decode, note = await see_through(
                in_thread(_tokenizer_decode, config.model.tokenizer_source, load)
            )
        return CheckReport(
            planned,
            (*note, *_preview(planned.train.sequences[0], decode)),
            resume,
            model_check=model_check,
        )
    except Exception as error:
        error.add_note(model_check)
        raise


def _tokenizer_decode(
    source: str, load: Callable[[str], Any]
) -> tuple[Callable[[list[int]], str], tuple[str, ...]]:
    """Return a decoder that shows a tokens dataset's targets as text, and a note.

    The decoder is the model's tokenizer. When the tokenizer cannot be loaded, for
    example because it is gated or the machine is offline, the decoder shows the token
    IDs instead, because the data checked out regardless. The note says when that
    happens.
    """
    try:
        return load(source).decode, ()
    except OSError as error:
        return str, (
            f"Targets are shown as token ids, because the {source} tokenizer did not load ({error})",
        )


def _preview(sequence: AnySequence, decode: Callable[[list[int]], str]) -> list[str]:
    """Decode the first sequence's targets so they can be verified before training."""
    if isinstance(sequence, DecisionSequence):
        return _decision_preview(sequence, decode)
    spans: list[list[int]] = []
    previous = False
    for token, trained in zip(sequence.ids, sequence.trained, strict=True):
        if trained and not previous:
            spans.append([])
        if trained:
            spans[-1].append(token)
        previous = trained
    return [f"Trained text of {sequence.row}, span by span:"] + [
        f"  {decode(span)!r}" for span in spans
    ]


def _decision_preview(sequence: DecisionSequence, decode: Callable[[list[int]], str]) -> list[str]:
    """Show the first decision row's attention boundary, option slots and target weights."""
    ranked = sorted(
        zip(sequence.slot_ids, sequence.labels, sequence.target, strict=True),
        key=lambda item: item[2],
        reverse=True,
    )
    shown = [
        f"{decode([token])!r} ({label})={weight:.3g}"
        for token, label, weight in ranked
        if weight > 0
    ]
    lines = [
        (
            f"Decision readout of {sequence.row}: {len(sequence.slot_ids)} option(s), "
            f"{sequence.length} tokens, decision_prefix_len {sequence.prefix_len}"
        ),
        f"  target: {', '.join(shown)}",
    ]
    tail = decode(list(sequence.ids[sequence.prefix_len :]))
    if len(tail) > 400:
        tail = tail[:400] + "..."
    lines.append(f"  readout block: {tail!r}")
    return lines


def assemble(
    config: Config,
    *,
    trainer: TrainerPort | None = None,
    renderer: AnyRenderer | None = None,
) -> Run:
    """Build a ``Run`` and everything it uses, from ``config`` and the resume manifest it names.

    You may pass a renderer. Otherwise preparation builds one in a worker thread before
    it renders the dataset.
    """
    resume = Manifest.resume_from(config.training.resume_from)
    # A resume trains on the base checkpoint that its run recorded.
    base_checkpoint = (
        recorded_base_checkpoint(config.model.base_checkpoint, resume.base_checkpoint)
        if resume
        else None
    )
    if trainer is None:
        trainer = Trainer(
            config,
            resume.trainer_state_path if resume else None,
            base_checkpoint=base_checkpoint,
        )
    return Run(config, trainer, renderer, resume=resume)


async def train(config: Config, *, source: ConfigSource | None = None) -> Outcome:
    """Fine-tune as ``config`` says, through the same entry point as ``loops run``.

    ``source`` is where the config came from, which the run's log records. ``Run`` on
    its own is silent. A caller that wants other sinks takes a run from ``assemble``
    and passes its own sink to ``execute``.
    """
    # The renderer is built first, because a renderer that cannot be built is the
    # config's fault, not a run's.
    run = assemble(config, renderer=await renderer_for(config))
    preamble = source.describe() if source else ()
    async with telemetry(run.out, config, group=run.run_id, preamble=preamble) as metrics:
        return await run.execute(metrics)
