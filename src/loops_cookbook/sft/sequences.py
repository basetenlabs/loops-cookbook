"""Turn conversations into supervised sequences, the tokens a model reads and the ones it learns.

One rule decides the targets for every model. **A token is trained when the trained
model's chat template has the model produce that token, in a trained turn, after the
turn's own generation prompt.** The rule needs only two facts that the renderer reports
for each token, namely which message owns it and whether the template has the model
generate it. So no model has code of its own here. docs/reference/sft.md sets out the
rule's consequences. For example, every turn learns to end, and a prefill is context.
A conversation that the rule cannot train is refused with the reason. It is never
trained some other way.
"""

from __future__ import annotations

import hashlib
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from baseten.loops.models import (
    Datum,
    EncodedTextChunk,
    ModelInput,
    TensorData,
)

from loops_cookbook.evidence import PromptChunk, packed_token_array
from loops_cookbook.llm.rendering import (
    Message,
    RenderedConversation,
    RenderedPrompt,
    RenderingError,
    Tool,
)
from loops_cookbook.sft.data import ChatExample, Row, TokenExample

IGNORE_INDEX = -100


class TrainingRenderer(Protocol):
    """What supervised training needs from a renderer. ``PrimeRenderer`` provides it."""

    @property
    def stop_sequences(self) -> tuple[str, ...] | tuple[int, ...]: ...

    def render(self, messages: Sequence[Message], tools: Sequence[Tool]) -> RenderedPrompt: ...

    def render_conversation(
        self, messages: Sequence[Message], tools: Sequence[Tool]
    ) -> RenderedConversation: ...

    def tokenize(self, text: str) -> tuple[int, ...]: ...

    def detokenize(self, ids: Sequence[int]) -> str: ...


class Refused(ValueError):
    """Raised for a conversation that the rule cannot train, with the reason."""


@dataclass(frozen=True, init=False)
class SupervisedSequence:
    """One training sequence, with every token the model reads and the ones it learns.

    A run holds every sequence until it ends, so each one is kept compact. Its IDs are
    machine integers, and one byte per token says whether that token trains. Its model
    input is stored as the runs of ``ids`` that its text chunks hold. ``ids``,
    ``trained``, ``model_input`` and ``datum()`` are rebuilt from these when asked for,
    and they equal what was given.
    """

    row: str
    """The name of the row this sequence trains, as ``file:line``."""
    _ids: array[int]
    _trained: bytes
    _chunks: tuple[int | PromptChunk, ...]
    """The model input's chunks.

    A text chunk that holds the next ``n`` of ``ids`` is stored as ``n``. Any other
    chunk, such as an image, is stored as itself."""

    def __init__(
        self, row: str, ids: Sequence[int], model_input: ModelInput, trained: Sequence[bool]
    ) -> None:
        object.__setattr__(self, "row", row)
        object.__setattr__(self, "_ids", _packed(ids))
        object.__setattr__(self, "_trained", bytes(trained))
        # datum() builds its targets with np.where, which broadcasts a length-one mask
        # instead of refusing it. So the lengths are checked here.
        if len(self._ids) != len(self._trained):
            raise ValueError(
                f"ids and trained must have the same length: {len(self._ids)} ids, "
                f"{len(self._trained)} trained flags"
            )
        chunks: list[int | PromptChunk] = []
        packed = self._array()
        position = 0
        for chunk in model_input.chunks:
            end = position + chunk.length
            spans_ids = isinstance(chunk, EncodedTextChunk) and np.array_equal(
                chunk.tokens, packed[position:end]
            )
            chunks.append(chunk.length if spans_ids else chunk)
            position = end
        object.__setattr__(self, "_chunks", tuple(chunks))

    def _array(self) -> np.ndarray:
        """Return a read-only view of ``_ids``. Nothing appends to ``_ids``, so the view cannot block it."""
        view = np.frombuffer(self._ids, self._ids.typecode)
        view.flags.writeable = False
        return view

    @property
    def length(self) -> int:
        """The number of tokens in the sequence."""
        return len(self._ids)

    @property
    def ids(self) -> tuple[int, ...]:
        """Every token ID the model reads, in order."""
        return tuple(self._ids)

    @property
    def trained(self) -> tuple[bool, ...]:
        """Whether each token in ``ids`` is one the model learns."""
        return tuple(map(bool, self._trained))

    @property
    def trained_tokens(self) -> int:
        """The number of tokens the model learns."""
        return self._trained.count(1)

    @property
    def model_input(self) -> ModelInput:
        """The sequence as Loops model input, with its text and image chunks."""
        chunks: list[PromptChunk] = []
        position = 0
        packed = self._array()
        for chunk in self._chunks:
            if isinstance(chunk, int):
                # A copy, so that the chunk does not keep this sequence's buffer alive. It
                # keeps its dtype, so the SDK refuses an ID that does not fit uint32.
                tokens = packed[position : position + chunk].copy()
                chunks.append(EncodedTextChunk(tokens=tokens))
                position += chunk
            else:
                chunks.append(chunk)
                position += chunk.length
        return ModelInput(chunks=chunks)

    def datum(self) -> Datum:
        """Build the Loops datum, in which position ``i`` reads token ``i`` and predicts token ``i + 1``."""
        trained = np.frombuffer(self._trained, np.uint8)[1:] != 0
        length = len(trained)
        targets = np.where(trained, self._array()[1:].astype(np.int64), IGNORE_INDEX)
        weights = trained.astype(np.float32)
        return Datum(
            model_input=_without_last_token(self.model_input),
            loss_fn_inputs={
                "target_tokens": TensorData(data=targets, dtype="int64", shape=[length]),
                "weights": TensorData(data=weights, dtype="float32", shape=[length]),
            },
        )


def _packed(ids: Sequence[int]) -> array[int]:
    """Pack ``ids`` in four bytes each, or in eight if an ID does not fit.

    A tokens row is held only to non-negative integers, so an ID may need eight bytes.
    """
    try:
        return array("I", ids)
    except OverflowError:
        return array("q", ids)


@dataclass(frozen=True)
class Supervised:
    """What one conversation became."""

    sequences: tuple[SupervisedSequence, ...]
    per_turn: bool
    """Whether the template's history differs from a turn's context.

    When it does, each trained turn is its own sequence."""


def supervise(row: Row, renderer: TrainingRenderer | None, *, max_seq_len: int) -> Supervised:
    """Build the sequences that train ``row``'s trained turns, or raise ``Refused``.

    Only a chat row needs ``renderer``. A tokens row is never rendered.
    """
    example = row.example
    if isinstance(example, TokenExample):
        # The row is taken as given. The user owns these targets, including stop tokens.
        sequence = SupervisedSequence(
            row.name,
            example.input_ids,
            ModelInput.from_ints(packed_token_array(example.input_ids)),
            tuple(bool(weight) for weight in example.weights),
        )
        if sequence.length > max_seq_len:
            raise Refused(f"{sequence.length} tokens, over max_seq_len {max_seq_len}")
        return Supervised((sequence,), per_turn=False)
    if not isinstance(example, ChatExample):
        raise TypeError(f"supervise handles chat and tokens rows, not {type(example).__name__}")
    if renderer is None:
        raise ValueError("a chat row needs the model's renderer")
    messages = example.chat_messages()
    tools = list(example.tools)
    turns = example.trained_turns
    stops = _stop_ids(renderer)
    try:
        whole = _conversation(renderer, messages, tools)
        prompts = {turn: _prompt(renderer.render(messages[:turn], tools)) for turn in turns}
        split = not all(_starts_with(whole.ids, prompts[turn].ids) for turn in turns)
        if not split:
            sequences = (_sequence(row, renderer, whole, messages, turns, prompts, tools, stops),)
        else:
            sequences = tuple(
                _turn_sequence(row, renderer, messages[: turn + 1], prompts[turn], tools, stops)
                for turn in turns
            )
    except RenderingError as error:
        raise Refused(f"the renderer refused it: {error}") from error
    for sequence in sequences:
        if sequence.length > max_seq_len:
            raise Refused(f"{sequence.length} tokens, over max_seq_len {max_seq_len}")
    return Supervised(sequences, per_turn=split)


def _turn_sequence(
    row: Row,
    renderer: TrainingRenderer,
    messages: list[dict[str, object]],
    prompt: RenderedPrompt,
    tools: Sequence[Tool],
    stops: frozenset[int],
) -> SupervisedSequence:
    """Build the sequence that trains only the last of ``messages``, after its own prompt."""
    turn = len(messages) - 1
    conversation = _conversation(renderer, messages, tools)
    if _starts_with(conversation.ids, prompt.ids):
        return _sequence(
            row, renderer, conversation, messages, (turn,), {turn: prompt}, tools, stops
        )
    return _written_after(row, renderer, conversation, messages, prompt, tools, stops)


def _written_after(
    row: Row,
    renderer: TrainingRenderer,
    conversation: RenderedConversation,
    messages: list[dict[str, object]],
    prompt: RenderedPrompt,
    tools: Sequence[Tool],
    stops: frozenset[int],
) -> SupervisedSequence:
    """Build the latest turn as the model writes it.

    The sequence is the prompt's own tokens, then the turn's text tokenized from where
    the prompt ends. This handles a template whose tokenizer merges a token across the
    end of the generation prompt. For example, Qwen and Nemotron prefill
    ``<think>\\n``, and an empty reasoning's ``\\n`` renders with it as one
    ``\\n\\n``. The full render is then not the prompt followed by anything. The model
    never reads that merged token, because it is given the prompt and writes the rest.
    The texts must still agree exactly, or the row is refused.
    """
    shared = next(
        (k for k, (a, b) in enumerate(zip(prompt.ids, conversation.ids)) if a != b),
        min(len(prompt.ids), len(conversation.ids)),
    )
    given = renderer.detokenize(prompt.ids[shared:])
    rendered = renderer.detokenize(conversation.ids[shared:])
    if not rendered.startswith(given):
        raise Refused(
            f"messages[{len(messages) - 1}] renders differently as the latest turn than "
            "after its own generation prompt, so no sequence shows it its context. For "
            "turns without reasoning_content, a template's thinking-off option, such as "
            "enable_thinking = false in [model] renderer_chat_template_kwargs, renders "
            "them the way the model writes them"
        )
    turn = len(messages) - 1
    # What trains here is the turn up to its stop. The template may add text after it.
    after_prompt = [
        (token, generated)
        for position, (token, owner, generated) in enumerate(
            zip(conversation.ids, conversation.owners, conversation.generated, strict=True)
        )
        if owner == turn and position >= len(prompt.ids)
    ]
    stop = next((k for k, (token, _) in enumerate(after_prompt) if token in stops), None)
    # Without a stop, all of the span trains. GLM's turn ends with the marker of the
    # message after it.
    span = after_prompt if stop is None else after_prompt[: stop + 1]
    if not all(generated for _, generated in span):
        raise Refused(
            f"messages[{turn}] has template text the model does not write after its "
            "generation prompt, which this turn's re-tokenized span cannot leave untrained"
        )
    written = renderer.tokenize(rendered[len(given) :])
    end = next((k + 1 for k, token in enumerate(written) if token in stops), None)
    if end is None:
        written = (*written, *_terminator(renderer, messages, tools, stops))
        end = len(written)
    ids = (*prompt.ids, *written[:end])
    model_input = prompt.prompt_input.append(
        EncodedTextChunk(tokens=packed_token_array(written[:end]))
    )
    trained = (*(False for _ in prompt.ids), *(True for _ in written[:end]))
    return SupervisedSequence(row.name, ids, model_input, trained)


def _sequence(
    row: Row,
    renderer: TrainingRenderer,
    conversation: RenderedConversation,
    messages: list[dict[str, object]],
    turns: Sequence[int],
    prompts: dict[int, RenderedPrompt],
    tools: Sequence[Tool],
    stops: frozenset[int],
) -> SupervisedSequence:
    owners = list(conversation.owners)

    def trains(position: int, turn: int, generated: bool) -> bool:
        # Only tokens past the turn's own generation prompt train. A prefilled token is
        # context.
        return generated and turn in turns and position >= len(prompts[turn].ids)

    trained = [
        trains(position, turn, generated)
        for position, (turn, generated) in enumerate(
            zip(owners, conversation.generated, strict=True)
        )
    ]
    ids, model_input = conversation.ids, conversation.model_input
    last = len(messages) - 1
    if last in turns and not _ends(ids, trained, owners, last, stops):
        terminator = _terminator(renderer, messages, tools, stops)
        ids = (*ids, *terminator)
        model_input = model_input.append(EncodedTextChunk(tokens=list(terminator)))
        trained = [*trained, *(True for _ in terminator)]
        owners = [*owners, *(last for _ in terminator)]
    for turn in turns:
        if not _ends(ids, trained, owners, turn, stops):
            raise Refused(
                f"messages[{turn}] has no trained stop token. The template does not have "
                "the model end this turn, so the model would never learn to"
            )
    # Nothing after the last target is ever read, so a template's trailing newline
    # would only cost a position.
    end = max(position for position, flag in enumerate(trained) if flag) + 1
    return SupervisedSequence(row.name, ids[:end], _first(model_input, end), trained[:end])


def _conversation(
    renderer: TrainingRenderer, messages: list[dict[str, object]], tools: Sequence[Tool]
) -> RenderedConversation:
    """Render ``messages``, refusing them unless each token the model writes belongs to its turn.

    The owning turn must be the assistant turn that writes the token. That includes the
    role marker that ends a turn, which GLM renders with the next message. A turn's
    targets are then its own tokens.
    """
    conversation = renderer.render_conversation(messages, tools)
    for position, (owner, generated) in enumerate(
        zip(conversation.owners, conversation.generated, strict=True)
    ):
        if generated and (owner < 0 or messages[owner]["role"] != "assistant"):
            whose = f"messages[{owner}], a {messages[owner]['role']}" if owner >= 0 else "none"
            raise Refused(
                f"the renderer has the model write token {position} but gives it to "
                f"{whose}. A token the model writes must belong to the assistant turn "
                "that writes it, including the role marker that ends the turn"
            )
    return conversation


def _ends(
    ids: Sequence[int],
    trained: Sequence[bool],
    owners: Sequence[int],
    turn: int,
    stops: frozenset[int],
) -> bool:
    """Whether ``turn``'s trained tokens include a stop token."""
    return any(
        trained[position] and owners[position] == turn and token in stops
        for position, token in enumerate(ids)
    )


def _terminator(
    renderer: TrainingRenderer,
    messages: list[dict[str, object]],
    tools: Sequence[Tool],
    stops: frozenset[int],
) -> tuple[int, ...]:
    """Return the tokens the template would have the model produce to end the final turn.

    The tokens are rendered rather than assumed. The message that naturally follows the
    turn is appended. That message is the tool results when the turn called tools, and
    the user's reply otherwise. The turn had no stop token, or it would not need a
    terminator, so the first stop token it now owns is where its terminator starts.
    """
    final = messages[-1]
    calls = final.get("tool_calls")
    follower: dict[str, object] = (
        {"role": "tool", "content": "", **_answering(calls)}
        if isinstance(calls, list) and calls
        else {"role": "user", "content": ""}
    )
    probe = _conversation(renderer, [*messages, follower], tools)
    last = len(messages) - 1
    owned = [
        token
        for token, owner, generated in zip(probe.ids, probe.owners, probe.generated, strict=True)
        if owner == last and generated
    ]
    start = next((k for k, token in enumerate(owned) if token in stops), None)
    if start is None:
        raise Refused(
            "the template gives the final turn no stop token, so the model would never "
            "learn to end it"
        )
    return tuple(owned[start:])


def _answering(calls: list[object]) -> dict[str, object]:
    first = calls[0]
    identity = first.get("id") if isinstance(first, dict) else None
    return {"tool_call_id": identity} if isinstance(identity, str) else {}


_PROBE_CALL_ID = "sft-probe-call-7f3a"


def check_renderer(renderer: object) -> None:
    """Refuse a renderer that SFT cannot train with, before any row is rendered.

    The renderer must have the whole ``TrainingRenderer`` surface, and its stop
    sequences must be token IDs. It must also not render tool call IDs. A template that
    writes them has the model generate them in its own format, such as Kimi K2's
    ``functions.{name}:{index}``. IDs in data from elsewhere only say how results name
    their calls. Training them as written would teach the model IDs that its own parser
    cannot read.
    """
    missing = [
        name
        for name in ("stop_sequences", "render", "render_conversation", "tokenize", "detokenize")
        if not hasattr(renderer, name)
    ]
    if missing:
        raise ValueError(
            f"the renderer lacks {', '.join(missing)}, which supervised training needs. "
            "Use a Prime renderer"
        )
    training: TrainingRenderer = renderer  # pyright: ignore[reportAssignmentType]
    _stop_ids(training)
    call = {"name": "probe", "arguments": {}}
    rendered = training.render_conversation(
        [
            {"role": "user", "content": "probe"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": _PROBE_CALL_ID, "type": "function", "function": call}],
            },
        ],
        [{"type": "function", "function": {"name": "probe", "parameters": {"type": "object"}}}],
    )
    if _PROBE_CALL_ID in training.detokenize(rendered.ids):
        raise ValueError(
            "this model's template renders tool call ids, so the model writes them in a "
            "format of its own. SFT does not yet rewrite a dataset's ids into that format"
        )


def _stop_ids(renderer: TrainingRenderer) -> frozenset[int]:
    stops = renderer.stop_sequences
    if not all(isinstance(stop, int) for stop in stops):
        raise RenderingError(
            "supervised training needs a renderer whose stop sequences are token IDs"
        )
    return frozenset(int(stop) for stop in stops)


def _prompt(rendered: RenderedPrompt | Sequence[int]) -> RenderedPrompt:
    return rendered if isinstance(rendered, RenderedPrompt) else RenderedPrompt.text(rendered)


def _starts_with(ids: Sequence[int], prefix: Sequence[int]) -> bool:
    return len(prefix) <= len(ids) and tuple(ids[: len(prefix)]) == tuple(prefix)


def _without_last_token(model_input: ModelInput) -> ModelInput:
    """Return the input positions, which are every token but the last. The last is only a target."""
    return _first(model_input, model_input.length - 1)


def _first(model_input: ModelInput, length: int) -> ModelInput:
    """Return the first ``length`` positions. The cut must fall in text, never inside an image."""
    chunks, remaining = [], length
    for chunk in model_input.chunks:
        if remaining >= chunk.length:
            chunks.append(chunk)
            remaining -= chunk.length
            continue
        if remaining:
            if not isinstance(chunk, EncodedTextChunk):
                raise RenderingError("a supervised sequence cannot end inside an image")
            chunks.append(EncodedTextChunk(tokens=chunk.tokens[:remaining]))
        break
    return ModelInput(chunks=chunks)


def digest(train: Sequence[SupervisedSequence], validation: Sequence[SupervisedSequence]) -> str:
    """Hash exactly what trains and what is held out, so that a resume can be checked.

    The hash covers the inputs, the targets, the order and which split each sequence is
    in. The model input is hashed as well as the IDs. An image is a run of placeholder
    tokens in the IDs, so two images of one size differ only in the model input. Each
    split is hashed with its length, so moving a held-out row into training changes
    the hash.
    """
    hasher = hashlib.sha256()
    for name, sequences in (("train", train), ("validation", validation)):
        hasher.update(f"{name}:{len(sequences)}".encode())
        for sequence in sequences:
            hasher.update(repr((sequence.row, sequence.ids, sequence.trained)).encode())
            hasher.update(sequence.model_input.model_dump_json().encode())
    return hasher.hexdigest()
