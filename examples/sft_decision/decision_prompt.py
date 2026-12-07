"""Render groundhog-1 decision prompts and turn them into `slot_readout` datums.

A decision model reads a state and a question, and gives each option a probability.
It never generates text. The probability of an option comes from the logit of the
option's label ("A", "B", ..., "AA", ...) at the last prompt token, which is the
readout token.

The prompt matches the format that groundhog-1 was trained on. That format comes
from `qev/prompt.py` in [OneJev](https://github.com/OmniJev/OneJev), the training code
that the groundhog-1 model card installs with its `setup.sh`.
"""

from __future__ import annotations

import bisect
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from baseten.loops import Datum, ModelInput, TensorData

SYSTEM_PROMPT = (
    "Apply the question to the state. Choose exactly one of the listed options. "
    "Respond with only its uppercase letter, with no explanation or reasoning."
)

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# The Gemma tokenizer splits these two-letter labels into two tokens, so the format
# skips them. Every slot label stays one token.
NOT_ONE_TOKEN = frozenset(
    {"BQ", "BZ", "CJ", "CQ", "CZ", "DQ", "DZ", "EJ", "EY", "FJ", "FQ", "FV", "FZ"}
    | {"GJ", "GK", "GQ", "GZ", "HJ", "IY", "JF", "JG", "JH", "JL", "JN", "JQ"}
)
# The trainer reads at most 256 slots for one question.
MAX_SLOTS = 256
SLOT_LABELS: tuple[str, ...] = tuple(
    list(LETTERS)
    + [a + b for a in LETTERS for b in LETTERS if a + b not in NOT_ONE_TOKEN][
        : MAX_SLOTS - len(LETTERS)
    ]
)
MAX_CHOICE_OPTIONS = 255
MAX_SCORE_LEVELS = 10

NOUL_INSTRUCTIONS = "Is the statement true, or is the answer to the question yes?"
NOUL_TRUE = "the statement is true / the answer is yes"
NOUL_FALSE = "the statement is false / the answer is no"

# The trainer ignores a target slot of -100. Padding uses it.
IGNORE_INDEX = -100


def render_entry(entry: Any) -> str:
    """Render an instructions or criteria entry, which may be text, JSON or null."""
    if entry is None:
        return ""
    if isinstance(entry, str):
        return entry.strip()
    return json.dumps(entry, ensure_ascii=False, indent=2)


def render_state(state: Any, compact: bool = False) -> str:
    """Render the state as text, writing a structured state as JSON.

    groundhog-1 saw structured states both indented and compact during training.
    """
    if state is None:
        return ""
    if isinstance(state, str):
        return state
    if compact:
        return json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(state, ensure_ascii=False, indent=2)


@dataclass(frozen=True)
class Question:
    """One question's options, in the order the prompt lists them."""

    kind: str
    instructions: str
    labels: list[str]
    names: list[str]
    descriptions: list[Any]


def parse_question(question: Mapping[str, Any]) -> Question:
    """Read a `noul`, `choice` or `score` question into its labels and option lines."""
    kind = question.get("type")
    criteria = question.get("criteria")
    instructions = render_entry(question.get("instructions"))
    if kind == "noul":
        crit = criteria or {}
        true = render_entry(crit["true"]) if crit.get("true") is not None else NOUL_TRUE
        false = render_entry(crit["false"]) if crit.get("false") is not None else NOUL_FALSE
        return Question(
            kind, instructions or NOUL_INSTRUCTIONS, ["yes", "no"], ["yes", "no"], [true, false]
        )
    if kind == "choice":
        if not isinstance(criteria, Mapping) or not criteria:
            raise ValueError("A choice question needs at least one option in criteria.")
        if len(criteria) > MAX_CHOICE_OPTIONS:
            raise ValueError(
                f"A choice question has {len(criteria)} options; the most is {MAX_CHOICE_OPTIONS}."
            )
        labels = list(criteria)
        return Question(
            kind,
            instructions or "Which option applies to the state?",
            labels,
            list(labels),
            [criteria[k] for k in labels],
        )
    if kind == "score":
        if not isinstance(criteria, Sequence) or isinstance(criteria, str) or not criteria:
            raise ValueError("A score question needs at least one level in criteria.")
        if len(criteria) > MAX_SCORE_LEVELS:
            raise ValueError(
                f"A score question has {len(criteria)} levels; the most is {MAX_SCORE_LEVELS}."
            )
        n = len(criteria)
        return Question(
            kind,
            instructions or "Which level describes the state?",
            [str(i) for i in range(n)],
            [f"level {i}" for i in range(n)],
            list(criteria),
        )
    raise ValueError(f"Unknown question type {kind!r}.")


def question_suffix(question: Question) -> str:
    """The question text that follows the state block in the user message."""
    letters = SLOT_LABELS[: len(question.labels)]
    header = "Rate the state:" if question.kind == "score" else "Question:"
    lines = []
    for letter, name, desc in zip(letters, question.names, question.descriptions, strict=True):
        text = render_entry(desc)
        lines.append(f"{letter}. {name}: {text}" if text else f"{letter}. {name}")
    noun = "letter" if len(letters) <= len(LETTERS) else "label"
    return (
        f"{header} {question.instructions}\n\nOptions:\n"
        + "\n".join(lines)
        + f"\n\nAnswer with one {noun}: {', '.join(letters)}."
    )


def target_vector(target: Mapping[str, float], labels: Sequence[str]) -> list[float]:
    """Return the target probabilities in slot order, normalized to sum to 1.

    A key that is not an option label is an error. Dropping it and renormalizing the
    rest could invert the target.
    """
    unknown = sorted(set(target) - set(labels), key=str)
    if unknown:
        raise ValueError(f"Target keys {unknown} are not option labels {list(labels)}.")
    vec = [target.get(label, 0.0) for label in labels]
    if any(
        isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) or v < 0
        for v in vec
    ):
        raise ValueError(
            f"Target {dict(target)} has a value that is not a finite, non-negative number."
        )
    total = sum(vec)
    if total <= 0:
        raise ValueError(f"Target {dict(target)} puts no probability on any option.")
    return [float(v) / total for v in vec]


@dataclass(frozen=True)
class DecisionPrompt:
    """A tokenized prompt that ends at the readout token.

    `prefix_len` counts the tokens of the system turn and the state block. The model's
    full-attention layers see that prefix and the question after it as two blocks.
    """

    input_ids: list[int]
    prefix_len: int
    labels: list[str]
    slot_ids: list[int]


class DecisionTokenizer:
    """Render and tokenize prompts with groundhog-1's chat template.

    `tokenizer` must be a Hugging Face fast tokenizer, because the prefix length comes
    from its character offsets.
    """

    def __init__(self, tokenizer: Any) -> None:
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError("DecisionTokenizer needs a fast tokenizer for character offsets.")
        self.tokenizer = tokenizer
        self.slot_ids = []
        for label in SLOT_LABELS:
            ids = tokenizer.encode(label, add_special_tokens=False)
            if len(ids) != 1 or tokenizer.decode(ids) != label:
                raise ValueError(f"Slot label {label!r} is not a single token.")
            self.slot_ids.append(ids[0])
        if len(set(self.slot_ids)) != len(self.slot_ids):
            raise ValueError("Two slot labels share a token.")

    def render(
        self,
        state: Any,
        question: Mapping[str, Any],
        order: Sequence[int] | None = None,
        compact_state: bool = False,
    ) -> DecisionPrompt:
        """Render one row.

        Training uses `order` to list the options in a new order, and `compact_state`
        to write a structured state as compact JSON.
        """
        q = parse_question(question)
        if order is not None:
            q = Question(
                q.kind,
                q.instructions,
                [q.labels[i] for i in order],
                [q.names[i] for i in order],
                [q.descriptions[i] for i in order],
            )
        suffix = question_suffix(q)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"<state>\n{render_state(state, compact_state)}\n</state>\n\n{suffix}",
            },
        ]
        # Gemma 4's template otherwise opens a thinking block before the readout token.
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        # The template already writes <bos>, so tokenizing must not add another.
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        # The prefix is every token that ends at or before the question's first character.
        ends = [end for _, end in enc["offset_mapping"]]
        prefix_len = bisect.bisect_right(ends, text.rindex(suffix))
        if not 0 < prefix_len < len(ids):
            raise ValueError(f"The state block takes {prefix_len} of {len(ids)} prompt tokens.")
        return DecisionPrompt(
            input_ids=ids,
            prefix_len=prefix_len,
            labels=q.labels,
            slot_ids=self.slot_ids[: len(q.labels)],
        )


def make_datum(prompt: DecisionPrompt, target: Mapping[str, float], width: int) -> Datum:
    """Build the `slot_readout` datum for one prompt and its target.

    `target_tokens` and `weights` have shape `[1, width]`. Every datum in one
    `forward_backward` call must use the same width, so slots past this prompt's
    options are padded.
    """
    k = len(prompt.slot_ids)
    if not k <= width <= MAX_SLOTS:
        raise ValueError(f"Width {width} must be between {k} and {MAX_SLOTS}.")
    pad = width - k
    return Datum(
        model_input=ModelInput.from_ints(prompt.input_ids),
        loss_fn_inputs={
            "decision_prefix_len": TensorData(data=[prompt.prefix_len], dtype="int64", shape=[]),
            "target_tokens": TensorData(
                data=prompt.slot_ids + [IGNORE_INDEX] * pad, dtype="int64", shape=[1, width]
            ),
            "weights": TensorData(
                data=target_vector(target, prompt.labels) + [0.0] * pad,
                dtype="float32",
                shape=[1, width],
            ),
        },
    )


def option_probs(logprobs: Any, datum: Datum) -> list[float]:
    """Return each option's probability from a `forward` output's `logprobs`.

    The trainer returns 0.0 for padded slots. Those entries are dropped before the
    softmax, because 0.0 would read as probability 1.
    """
    targets = datum.loss_fn_inputs["target_tokens"].data
    kept = [float(lp) for t, lp in zip(targets, logprobs.data, strict=True) if t != IGNORE_INDEX]
    top = max(kept)
    weights = [math.exp(lp - top) for lp in kept]
    total = sum(weights)
    return [w / total for w in weights]
