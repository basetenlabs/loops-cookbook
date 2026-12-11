"""Scan tagged completions with linear token-boundary lookup.

The scanner is adapted from ``renderers.tagged`` in PrimeIntellect-ai/renderers 0.2.0.
Copyright 2026 Prime Intellect. The Apache License 2.0 is in ``renderers-LICENSE.txt``.
The cookbook changed token-boundary lookup to use one incremental decoding pass.
"""

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

from renderers.reasoning import ReasoningBoundary
from renderers.tagged import TaggedGrammar, TaggedResponse, TaggedToolBlock


@dataclass(frozen=True)
class _Lexeme:
    terminal: str
    text: str
    start: int
    end: int


def _decode(tokenizer, ids: list[int]) -> str:
    return tokenizer.decode(ids, skip_special_tokens=False) if ids else ""


def _stream_decoded_ends(
    tokenizer, ids: list[int], text: str
) -> tuple[list[int], list[bool]] | None:
    """Return the streamed text length after each token, and whether bytes are pending.

    Where no bytes are pending, the streamed length is the length of decoding the
    prefix in one batch. Where bytes are pending, batch decoding may already show text
    or replacement characters that the stream holds back.
    """
    from tokenizers.decoders import DecodeStream

    backend = getattr(tokenizer, "_tokenizer", tokenizer)
    stream = DecodeStream(skip_special_tokens=False)
    chunks: list[str] = []
    ends: list[int] = []
    pending: list[bool] = []
    decoded_end = 0
    try:
        for token_id in ids:
            chunk = stream.step(backend, token_id)
            if chunk is not None:
                chunks.append(chunk)
                decoded_end += len(chunk)
            ends.append(decoded_end)
            pending.append(chunk is None)
    except (AttributeError, TypeError, ValueError, RuntimeError, OverflowError):
        return None
    return (ends, pending) if "".join(chunks) == text else None


def _text_lexemes(
    tokenizer, ids: list[int], offset: int, markers: Mapping[str, str]
) -> Iterator[_Lexeme]:
    text = _decode(tokenizer, ids)
    if not markers:
        yield _Lexeme("text", text, offset, offset + len(ids))
        return
    pattern = "|".join(
        re.escape(marker)
        for marker in sorted(markers, key=lambda marker: len(marker), reverse=True)
    )
    matches = list(re.finditer(pattern, text))
    streamed = _stream_decoded_ends(tokenizer, ids, text) if matches else None
    cursor = 0
    token_cursor = 0
    decoded_end = 0

    def batch_end(count: int) -> int:
        return len(_decode(tokenizer, ids[:count]))

    def token_boundary(char_offset: int, *, end: bool) -> int:
        """Walk to the first prefix whose batch decoding reaches ``char_offset``, as Prime does.

        The walk reads streamed lengths where no bytes are pending. A run of tokens with
        bytes pending is decoded in batch only if ``char_offset`` can fall inside it.
        Inside a run, batch decoding shows the text the run completes so far and at most
        one replacement character per token, so its length stays within the bound below.
        """
        nonlocal token_cursor, decoded_end
        while decoded_end < char_offset and token_cursor < len(ids):
            if streamed is None:
                token_cursor += 1
                decoded_end = batch_end(token_cursor)
                continue
            ends, pending = streamed
            if not pending[token_cursor]:
                token_cursor += 1
                decoded_end = ends[token_cursor - 1]
                continue
            # The prefix of ``flushed`` tokens is the first after the run with none pending.
            flushed = token_cursor
            while flushed < len(ids) and pending[flushed]:
                flushed += 1
            flushed += 1
            if flushed <= len(ids) and (
                max(ends[flushed - 1], decoded_end + flushed - token_cursor) < char_offset
            ):
                token_cursor = flushed
                decoded_end = ends[flushed - 1]
                continue
            token_cursor += 1
            decoded_end = batch_end(token_cursor)
        # A token may contain both framing whitespace and part of a delimiter.
        # Cover the whole token without re-encoding or editing sampled IDs.
        return offset + token_cursor - int(not end and decoded_end > char_offset)

    for match in matches:
        start = token_boundary(match.start(), end=False)
        end = token_boundary(match.end(), end=True)
        yield _Lexeme("text", text[cursor : match.start()], offset, start)
        yield _Lexeme(markers[match.group()], match.group(), start, end)
        cursor = match.end()
    yield _Lexeme("text", text[cursor:], offset, offset + len(ids))


def _lex(
    tokenizer,
    ids: list[int],
    atomic_markers: Mapping[int, str],
    text_markers: Mapping[str, str],
) -> Iterator[_Lexeme]:
    """Atomic terminals match IDs; textual terminals match only decoded runs.

    In particular, spelling an atomic marker with ordinary tokens leaves it as
    text. Splitting at atomic tokens also prevents a textual match across one.
    """
    start = 0
    for i, token_id in enumerate(ids):
        if token_id not in atomic_markers:
            continue
        yield from _text_lexemes(tokenizer, ids[start:i], start, text_markers)
        yield _Lexeme(atomic_markers[token_id], _decode(tokenizer, [token_id]), i, i + 1)
        start = i + 1
    yield from _text_lexemes(tokenizer, ids[start:], start, text_markers)


def scan_tagged_response(
    tokenizer,
    ids: list[int],
    *,
    thinking: bool,
    atomic_markers: Mapping[int, str],
    grammar: TaggedGrammar,
) -> TaggedResponse:
    """Classify channels and tool blocks in one pass over the same terminals.

    ``tool`` owns its payload until the grammar transitions out of it: reasoning
    delimiters and nested openers there are payload, not independent scans.
    Tool argument conversion is left to the model-specific parser.
    """
    state = "reasoning" if thinking else "content"
    opened = thinking
    reasoning: list[str] = []
    content: list[str] = []
    tools: list[TaggedToolBlock] = []
    tool_text: list[str] = []
    tool_start = 0
    for lexeme in _lex(tokenizer, ids, atomic_markers, grammar.text_markers):
        next_state = grammar.transitions.get((state, lexeme.terminal))
        if next_state is None:
            if state == "tool":
                tool_text.append(lexeme.text)
            elif state == "reasoning":
                reasoning.append(lexeme.text)
            elif state == "content":
                content.append(lexeme.text)
            continue
        if state == "tool" and next_state != "tool":
            closed = lexeme.terminal == "tool_end"
            if closed:
                tool_text.append(lexeme.text)
            tools.append(
                TaggedToolBlock(
                    "".join(tool_text),
                    (tool_start, lexeme.end if closed else lexeme.start),
                    closed,
                )
            )
        elif state != "tool" and next_state == "tool":
            tool_start = lexeme.start
            tool_text = [lexeme.text]
        state = next_state
        opened |= state == "reasoning"
    if state == "tool":
        tools.append(TaggedToolBlock("".join(tool_text), (tool_start, len(ids)), False))
    return TaggedResponse(
        ReasoningBoundary(state == "reasoning", "".join(reasoning) if opened else None),
        "".join(content),
        tools,
    )
