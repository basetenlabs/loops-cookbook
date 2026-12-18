"""Decision model rendering, batch padding and scoring for the Loops ``slot_readout`` loss.

A decision row is a state, a typed question (``choice``, ``noul`` or ``score``) and a
target probability distribution over its options. Each row trains at one readout
position, the last token of the prompt, over up to 256 single-token option labels.

``QevDecisionRenderer`` implements the ``qev-labels-v2`` prompt format shared by Base
Labs' decision models (``baselabs/groundhog-1``, ``baselabs/bison-1``,
``baselabs/mammoth-1``, ``baselabs/elephant-1`` and ``baselabs/joey-1``), including the
2-block bidirectional attention prefix boundary (``decision_prefix_len``) and per-epoch
option-order and state-formatting augmentations. Any other prompt format can plug in
through ``[model] renderer = "module:callable"`` by implementing ``DecisionRenderer``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
from array import array
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from baseten.loops.models import Datum, ModelInput, TensorData

from loops_cookbook.evidence import JsonValue
from loops_cookbook.llm.factory import describe, import_factory, load_tokenizer
from loops_cookbook.llm.rendering import RenderingError
from loops_cookbook.sft.config import Config
from loops_cookbook.sft.data import (
    ChoiceQuestion,
    DecisionExample,
    NoulQuestion,
    Row,
    ScoreQuestion,
)
from loops_cookbook.sft.sequences import IGNORE_INDEX, Refused

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "Apply the question to the state. Choose exactly one of the listed options. "
    "Respond with only its uppercase letter, with no explanation or reasoning."
)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# The Gemma tokenizer splits these 25 two-letter labels into two tokens, so qev-labels-v2
# skips them and keeps every slot label a single token.
NOT_ONE_TOKEN = frozenset(
    {
        "BQ",
        "BZ",
        "CJ",
        "CQ",
        "CZ",
        "DQ",
        "DZ",
        "EJ",
        "EY",
        "FJ",
        "FQ",
        "FV",
        "FZ",
        "GJ",
        "GK",
        "GQ",
        "GZ",
        "HJ",
        "IY",
        "JF",
        "JG",
        "JH",
        "JL",
        "JN",
        "JQ",
    }
)
MAX_SLOTS = 256
SLOT_LABELS: tuple[str, ...] = tuple(
    [
        *LETTERS,
        *(a + b for a in LETTERS for b in LETTERS if a + b not in NOT_ONE_TOKEN),
    ][:MAX_SLOTS]
)

NOUL_INSTRUCTIONS = "Is the statement true, or is the answer to the question yes?"
NOUL_TRUE = "the statement is true / the answer is yes"
NOUL_FALSE = "the statement is false / the answer is no"
CHOICE_INSTRUCTIONS = "Which option applies to the state?"
SCORE_INSTRUCTIONS = "Which level describes the state?"

_QEV_FACTORY = "loops_cookbook.sft:qev_decision_renderer"

# Decision models that ship with the qev-labels-v2 format, keyed by repo ID.
DECISION_RENDERERS: dict[str, str] = {
    "baselabs/groundhog-1": _QEV_FACTORY,
    "baselabs/bison-1": _QEV_FACTORY,
    "baselabs/mammoth-1": _QEV_FACTORY,
    "baselabs/elephant-1": _QEV_FACTORY,
    "baselabs/joey-1": _QEV_FACTORY,
}
_BY_FOLDED_MODEL = {name.casefold(): path for name, path in DECISION_RENDERERS.items()}


def cookbook_decision_renderer(model_name: str) -> str | None:
    """Return the cookbook's decision renderer factory for ``model_name``, ignoring case."""
    return _BY_FOLDED_MODEL.get(model_name.casefold())


@dataclass(frozen=True)
class DecisionPrompt:
    """One rendered decision prompt and the aligned option readout it trains on."""

    input_ids: tuple[int, ...]
    """Prompt token IDs ending at the generation prompt, where the readout happens."""
    slot_ids: tuple[int, ...]
    """Single-token option IDs read out at the final prompt position (``1..256``)."""
    target: tuple[float, ...]
    """Target probabilities aligned with ``slot_ids``, non-negative and summing to 1."""
    labels: tuple[str, ...]
    """Human-readable option labels aligned with ``slot_ids``, for previews and logs."""
    prefix_len: int
    """Token boundary for 2-block bidirectional attention (``decision_prefix_len``).

    ``slot_readout`` refuses a batch in which any row lacks it.
    """

    def __post_init__(self) -> None:
        if not self.input_ids:
            raise ValueError("input_ids must not be empty")
        if any(token < 0 for token in self.input_ids):
            raise ValueError("input_ids must be non-negative integers")
        slots = len(self.slot_ids)
        if not 1 <= slots <= MAX_SLOTS:
            raise ValueError(f"slot_ids must have between 1 and {MAX_SLOTS} entries, got {slots}")
        if any(token < 0 for token in self.slot_ids):
            raise ValueError("slot_ids must be non-negative integers")
        if len(set(self.slot_ids)) != slots:
            raise ValueError("slot_ids must be unique")
        if len(self.target) != slots:
            raise ValueError(f"target has {len(self.target)} entries for {slots} slot_ids")
        if len(self.labels) != slots:
            raise ValueError(f"labels has {len(self.labels)} entries for {slots} slot_ids")
        if any(not math.isfinite(weight) or weight < 0.0 for weight in self.target):
            raise ValueError("target entries must be finite and non-negative")
        total = sum(self.target)
        if not math.isclose(total, 1.0, rel_tol=1e-4, abs_tol=1e-4):
            raise ValueError(f"target must sum to 1.0, got {total}")
        if not (0 < self.prefix_len < len(self.input_ids)):
            raise ValueError(
                f"prefix_len {self.prefix_len} must satisfy 0 < prefix_len < {len(self.input_ids)}"
            )


class DecisionRenderer(Protocol):
    """What decision SFT needs from a prompt renderer."""

    def render(
        self, example: DecisionExample, *, rng: random.Random | None = None
    ) -> DecisionPrompt:
        """Render ``example``.

        ``rng`` is ``None`` for canonical rendering (preflight checks and validation).
        During training, each epoch passes a seeded ``rng`` so the renderer can apply
        training augmentations such as option-order shuffling and compact state JSON.
        """
        ...

    def detokenize(self, ids: Sequence[int]) -> str: ...


class QevDecisionRenderer:
    """The ``qev-labels-v2`` decision renderer used by Base Labs' decision models.

    Options are labeled ``A``..``Z`` followed by single-token two-letter pairs, up to
    256 slots. The state sits inside ``<state>...</state>`` in attention block 0, and
    the question, options and ``Answer:`` prompt sit in attention block 1, split by
    ``decision_prefix_len``.

    When ``rng`` is provided during training, ``choice`` and ``noul`` options and their
    target probabilities are shuffled together and structured JSON states are rendered
    compactly 50% of the time. Ordinal ``score`` questions keep their level order, and
    rows with ``metadata.fixed_order = true`` keep both their canonical option order and indent-2 state formatting.
    """

    def __init__(
        self,
        tokenizer: Any,
        chat_template_kwargs: Mapping[str, JsonValue] | None = None,
    ) -> None:
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError(
                "QevDecisionRenderer requires a fast tokenizer (return_offsets_mapping=True)"
            )
        self._tokenizer = tokenizer
        self._chat_template_kwargs = dict(chat_template_kwargs or {})
        self._slot_labels, self._slot_ids = _resolve_slot_tokens(tokenizer)

    @property
    def slot_labels(self) -> tuple[str, ...]:
        """The single-token option labels this tokenizer supports, in order."""
        return self._slot_labels

    @property
    def slot_ids(self) -> tuple[int, ...]:
        """The token IDs corresponding to ``slot_labels``."""
        return self._slot_ids

    def render(
        self, example: DecisionExample, *, rng: random.Random | None = None
    ) -> DecisionPrompt:
        header, instructions, labels, names, descriptions = _question_parts(example)
        target = example.target_distribution()
        count = len(labels)
        if count > len(self._slot_ids):
            raise RenderingError(
                f"question has {count} options, which exceeds this tokenizer's "
                f"{len(self._slot_ids)} single-token option labels"
            )
        compact_state = False
        if rng is not None and not _is_fixed_order(example):
            if not isinstance(example.question, ScoreQuestion):
                order = rng.sample(range(count), count)
                labels = tuple(labels[index] for index in order)
                names = tuple(names[index] for index in order)
                descriptions = tuple(descriptions[index] for index in order)
                target = tuple(target[index] for index in order)
            compact_state = rng.random() < 0.5
        letters = self._slot_labels[:count]
        option_lines = [
            f"{slot}. {name}: {description}" if description else f"{slot}. {name}"
            for slot, name, description in zip(letters, names, descriptions, strict=True)
        ]
        noun = "letter" if count <= len(LETTERS) else "label"
        suffix = (
            f"{header} {instructions}\n\n"
            "Options:\n"
            + "\n".join(option_lines)
            + f"\n\nAnswer with one {noun}: {', '.join(letters)}."
        )
        state_text = _format_state(example.state, compact=compact_state)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"<state>\n{state_text}\n</state>\n\n{suffix}"},
        ]
        template_kwargs: dict[str, Any] = {
            "enable_thinking": False,
            **self._chat_template_kwargs,
        }
        text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **template_kwargs,
        )
        encoded = self._tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        input_ids = tuple(int(token) for token in encoded["input_ids"])
        ends = [int(end) for _, end in encoded["offset_mapping"]]
        suffix_start = text.rindex(suffix)
        # The first token that ends after the question starts. A scan, not a bisect,
        # because a tokenizer may give special tokens the offsets (0, 0).
        prefix_len = next(
            (index for index, end in enumerate(ends) if end > suffix_start), len(ends)
        )
        if not (0 < prefix_len < len(input_ids)):
            raise RenderingError(
                f"could not locate the state/question boundary: prefix_len={prefix_len} "
                f"for {len(input_ids)} tokens"
            )
        return DecisionPrompt(
            input_ids=input_ids,
            slot_ids=self._slot_ids[:count],
            target=target,
            labels=labels,
            prefix_len=prefix_len,
        )

    def detokenize(self, ids: Sequence[int]) -> str:
        return str(self._tokenizer.decode(list(ids), skip_special_tokens=False))


def qev_decision_renderer(
    tokenizer: Any, chat_template_kwargs: Mapping[str, JsonValue]
) -> QevDecisionRenderer:
    """Factory for ``QevDecisionRenderer``, matching ``[model] renderer = "module:callable"``."""
    return QevDecisionRenderer(tokenizer, chat_template_kwargs)


def _resolve_slot_tokens(tokenizer: Any) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Resolve single-token option labels for ``tokenizer``.

    All 26 single letters ``A``..``Z`` must be single round-trip tokens. Two-letter
    labels from ``SLOT_LABELS`` are included whenever they are single round-trip tokens
    with unique IDs. For Gemma-family tokenizers (all Base Labs decision models), all
    256 entries of ``SLOT_LABELS`` qualify verbatim.
    """
    labels: list[str] = []
    ids: list[int] = []
    seen: set[int] = set()
    for label in SLOT_LABELS:
        encoded = tokenizer.encode(label, add_special_tokens=False)
        is_single = (
            len(encoded) == 1 and int(encoded[0]) not in seen and tokenizer.decode(encoded) == label
        )
        if not is_single:
            if len(label) == 1:
                raise ValueError(
                    f"option label {label!r} is not a single round-trip token in this tokenizer "
                    f"(encoded as {encoded!r})"
                )
            continue
        token = int(encoded[0])
        labels.append(label)
        ids.append(token)
        seen.add(token)
    return tuple(labels), tuple(ids)


def _is_fixed_order(example: DecisionExample) -> bool:
    """Return whether ``example`` opts out of training-time augmentation via ``fixed_order``."""
    return example.metadata.get("fixed_order") is True


def _render_entry(entry: JsonValue) -> str:
    if entry is None:
        return ""
    if isinstance(entry, str):
        return entry.strip()
    return json.dumps(entry, indent=2, ensure_ascii=False)


def _question_parts(
    example: DecisionExample,
) -> tuple[str, str, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Return ``(header, instructions, labels, display_names, descriptions)`` for ``example``."""
    question = example.question
    instructions = _render_entry(question.instructions)
    if isinstance(question, ChoiceQuestion):
        labels = question.labels
        descriptions = tuple(_render_entry(question.criteria[label]) for label in labels)
        return "Question:", instructions or CHOICE_INSTRUCTIONS, labels, labels, descriptions
    if isinstance(question, NoulQuestion):
        criteria = question.criteria
        true_desc = (
            _render_entry(criteria.true) if criteria and criteria.true is not None else NOUL_TRUE
        )
        false_desc = (
            _render_entry(criteria.false) if criteria and criteria.false is not None else NOUL_FALSE
        )
        return (
            "Question:",
            instructions or NOUL_INSTRUCTIONS,
            ("yes", "no"),
            ("yes", "no"),
            (true_desc, false_desc),
        )
    assert isinstance(question, ScoreQuestion)
    labels = question.labels
    names = tuple(f"level {level}" for level in labels)
    descriptions = tuple(_render_entry(entry) for entry in question.criteria)
    return "Rate the state:", instructions or SCORE_INSTRUCTIONS, labels, names, descriptions


def _format_state(state: JsonValue, *, compact: bool) -> str:
    if state is None:
        return ""
    if isinstance(state, str):
        return state
    if compact:
        return json.dumps(state, separators=(",", ":"), ensure_ascii=False)
    return json.dumps(state, indent=2, ensure_ascii=False)


def build_decision_renderer(
    config: Config,
    *,
    load: Callable[[str], Any] = load_tokenizer,
) -> DecisionRenderer:
    """Build the decision renderer for ``config``, or raise ``ValueError`` if none is selected."""
    model_name = config.model.base_model
    tokenizer_source = config.model.tokenizer_source
    selected = config.model.renderer or cookbook_decision_renderer(model_name)
    if selected is None:
        raise ValueError(
            f"No built-in decision renderer is registered for {model_name}. "
            f'Set [model] renderer = "{_QEV_FACTORY}" for the qev-labels-v2 format, '
            'or set [model] renderer = "module:callable" to supply your own DecisionRenderer.'
        )
    tokenizer = load(tokenizer_source)
    factory = import_factory(selected)
    renderer = factory(tokenizer, dict(config.model.renderer_chat_template_kwargs))
    check_decision_renderer(renderer)
    source = config.model.renderer or f"the cookbook's for {model_name}: {selected}"
    logger.info(
        "Decision renderer for %s: %s (%s); tokenizer %s",
        model_name,
        describe(renderer),
        source,
        tokenizer_source,
    )
    return renderer


def check_decision_renderer(renderer: object) -> None:
    """Refuse a decision renderer that lacks the ``DecisionRenderer`` methods."""
    missing = [name for name in ("render", "detokenize") if not hasattr(renderer, name)]
    if missing:
        raise ValueError(
            f"the decision renderer lacks {', '.join(missing)}, which decision training needs"
        )


@dataclass(frozen=True, init=False)
class DecisionSequence:
    """One validated, canonically rendered decision row.

    Its canonical prompt tokens are packed like ``SupervisedSequence``. When ``example``
    is kept (for training rows), each epoch re-renders the row with a seeded RNG. By
    default, the option-order and state-format augmentations then vary across epochs
    while staying reproducible on resume.
    """

    row: str
    _ids: array[int]
    slot_ids: tuple[int, ...]
    target: tuple[float, ...]
    labels: tuple[str, ...]
    prefix_len: int
    example: DecisionExample | None

    def __init__(
        self,
        row: str,
        prompt: DecisionPrompt,
        *,
        example: DecisionExample | None = None,
    ) -> None:
        object.__setattr__(self, "row", row)
        object.__setattr__(self, "_ids", _packed(prompt.input_ids))
        object.__setattr__(self, "slot_ids", prompt.slot_ids)
        object.__setattr__(self, "target", prompt.target)
        object.__setattr__(self, "labels", prompt.labels)
        object.__setattr__(self, "prefix_len", prompt.prefix_len)
        object.__setattr__(self, "example", example)

    @property
    def length(self) -> int:
        return len(self._ids)

    @property
    def ids(self) -> tuple[int, ...]:
        return tuple(self._ids)

    @property
    def trained_tokens(self) -> int:
        """Each decision row reads out at one prompt position."""
        return 1

    def prompt(self) -> DecisionPrompt:
        """Rebuild the canonical ``DecisionPrompt``."""
        return DecisionPrompt(
            input_ids=self.ids,
            slot_ids=self.slot_ids,
            target=self.target,
            labels=self.labels,
            prefix_len=self.prefix_len,
        )


def _packed(ids: Sequence[int]) -> array[int]:
    try:
        return array("I", ids)
    except OverflowError:
        return array("q", ids)


def supervise_decision(
    row: Row,
    renderer: DecisionRenderer | None,
    *,
    max_seq_len: int,
    keep_example: bool = True,
) -> DecisionSequence:
    """Canonically render and check one decision row, or raise ``Refused``."""
    if not isinstance(row.example, DecisionExample):
        raise TypeError(f"expected a DecisionExample row, got {type(row.example).__name__}")
    if renderer is None:
        raise ValueError("a decision row needs a decision renderer")
    try:
        prompt = renderer.render(row.example, rng=None)
    except (RenderingError, ValueError) as error:
        raise Refused(f"the renderer refused it: {error}") from error
    if len(prompt.input_ids) > max_seq_len:
        raise Refused(f"{len(prompt.input_ids)} tokens, over max_seq_len {max_seq_len}")
    return DecisionSequence(row.name, prompt, example=row.example if keep_example else None)


def pad_decision_batch(prompts: Sequence[DecisionPrompt]) -> list[Datum]:
    """Build ``slot_readout`` datums padded to the batch's widest option count ``W``."""
    if not prompts:
        return []
    width = max(len(prompt.slot_ids) for prompt in prompts)
    if width > MAX_SLOTS:
        raise ValueError(f"batch width {width} exceeds slot_readout limit of {MAX_SLOTS}")
    datums: list[Datum] = []
    for prompt in prompts:
        count = len(prompt.slot_ids)
        targets = np.full((1, width), IGNORE_INDEX, dtype=np.int64)
        targets[0, :count] = prompt.slot_ids
        weights = np.zeros((1, width), dtype=np.float32)
        weights[0, :count] = prompt.target
        inputs: dict[str, TensorData] = {
            "target_tokens": TensorData(data=targets, dtype="int64", shape=[1, width]),
            "weights": TensorData(data=weights, dtype="float32", shape=[1, width]),
            "decision_prefix_len": TensorData(data=[prompt.prefix_len], dtype="int64", shape=[]),
        }
        datums.append(
            Datum(
                model_input=ModelInput.from_ints(list(prompt.input_ids)),
                loss_fn_inputs=inputs,
            )
        )
    return datums


def render_decision_batch(
    sequences: Sequence[DecisionSequence],
    indices: Sequence[int],
    renderer: DecisionRenderer,
    *,
    seed: int,
    epoch: int,
    max_seq_len: int,
) -> list[Datum]:
    """Render one training batch with deterministic per-``(seed, epoch, index)`` augmentation."""
    prompts: list[DecisionPrompt] = []
    for index in indices:
        sequence = sequences[index]
        if sequence.example is None:
            prompts.append(sequence.prompt())
            continue
        rng = random.Random(f"{seed}:{epoch}:{index}")
        prompt = renderer.render(sequence.example, rng=rng)
        if len(prompt.input_ids) > max_seq_len:
            # Rare BPE merge differences after option shuffling can add a token on a
            # row that sat right at max_seq_len; fall back to the verified canonical prompt.
            prompt = sequence.prompt()
        prompts.append(prompt)
    return pad_decision_batch(prompts)


def decision_digest(
    train: Sequence[DecisionSequence], validation: Sequence[DecisionSequence]
) -> str:
    """Hash canonical decision renders across both splits so a resume checks exact data.

    A training row's ``fixed_order`` flag is hashed too, because it decides whether the
    row is augmented, so flipping it changes the batches a resumed run would train.
    """
    hasher = hashlib.sha256()
    for name, sequences in (("train", train), ("validation", validation)):
        hasher.update(f"{name}:{len(sequences)}".encode())
        for sequence in sequences:
            hasher.update(
                repr(
                    (
                        sequence.row,
                        sequence.ids,
                        sequence.slot_ids,
                        sequence.target,
                        sequence.prefix_len,
                        sequence.example is not None and _is_fixed_order(sequence.example),
                    )
                ).encode()
            )
    return hasher.hexdigest()
