"""The cookbook's renderer for Kimi K3.1 Pro, with its own parser and bridge.

Kimi K3.1 Pro ships no Jinja chat template. Its prompts come from ``encoding_k3.py`` in
the model's repository, which ``apply_chat_template`` calls. This renderer writes the
same tokens as that encoder at moonshotai/Kimi-K3.1-Pro commit
d9e99b0792a5e93b78ea9bea62a68167e36ddd9e. The contract tests compare the two.

The format is a tag envelope that Moonshot calls XTML. A tag opens as
``<|open|>name attrs<|sep|>`` and closes as ``<|close|>name<|sep|>``. Every message ends
in ``<|end_of_msg|>``, which is also the token that ends the model's turn. An assistant
turn holds a ``think`` channel, then a ``response`` channel, then any calls in a
``tools`` channel. Each call writes each argument with the type the model gives it:

    <|open|>call tool="bash" index="1"<|sep|>
    <|open|>argument key="command" type="string"<|sep|>ls<|close|>argument<|sep|>
    <|close|>call<|sep|>

The encoder encodes the structural markers as control tokens and all text, including
attribute values, as ordinary tokens. So a message that quotes ``<|open|>`` decodes to
the same text as the marker, and this module reads replies from token IDs, never from
decoded text. Only the control tokens open or close a tag.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict
from renderers.base import (
    ParsedResponse,
    ParsedToolCall,
    RenderedTokens,
    ToolCallParseStatus,
    extract_message_tool_names,
)
from renderers.parsing import _extract_tool_names

from loops_cookbook.llm.prime import PrimeRenderer

_OPEN, _CLOSE, _SEP, _END = "<|open|>", "<|close|>", "<|sep|>", "<|end_of_msg|>"
_TOOLS_HEADER = "# Tools\nHere are the available tools, described in JSONSchema.\n\n```json\n"
_DYNAMIC_TOOLS_HEADER = (
    "## New Tools Available\n"
    "The system dynamically extends the toolset via lazy-loading.\n"
    "You have access to all existing and extended tools.\n"
    "Here are the specs for the extended tools.\n\n"
    "```json\n"
)
_EFFORT_BODY = (
    "`thinking_effort` guides on how much to think in your thinking channel (not including "
    "the response channel), supported values include `low`, `medium`, `high`, and `max`.\n"
    "Now the system is invoked with `thinking_effort={effort}`."
)
# One attribute as the encoder writes it: a space, the key, then the value in quotes.
_ATTRIBUTE = re.compile(r' ([^\s="]+)="([^"]*)"')

# A piece of the prompt: its text, whether it is a control token, the index of the
# message that owns it (-1 for none), and whether the model generates it.
_Piece = tuple[str, bool, int, bool]


def renderer(tokenizer, chat_template_kwargs):
    """Build the renderer for Kimi K3.1 Pro, which the cookbook selects for it."""
    built = KimiK3Renderer(tokenizer, KimiK3RendererConfig(**dict(chat_template_kwargs)))
    return PrimeRenderer(built, prepare_extension=built.prepare_extension)


class KimiK3RendererConfig(BaseModel):
    """The encoder's options. ``apply_chat_template`` defaults the effort to ``max``."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    thinking: bool = True
    thinking_effort: Literal["low", "high", "max"] | None = "max"


class KimiK3Renderer:
    """Renders Kimi K3.1 Pro's XTML prompts, and parses and bridges its replies by token ID."""

    reads_calls_whole = True  # a block is read whole or reported, never in part
    is_multimodal = False  # Images render as one pad the engine expands; not supported.

    def __init__(self, tokenizer, config: KimiK3RendererConfig | None = None):
        self._tokenizer = tokenizer
        self.config = config or KimiK3RendererConfig()
        self._open, self._close, self._sep, self._end = (
            self._id(token) for token in (_OPEN, _CLOSE, _SEP, _END)
        )
        self._markers = {self._open, self._close, self._sep, self._end}

    def _id(self, token: str) -> int:
        ids = self._tokenizer.encode(token, allow_special_tokens=True)
        if len(ids) != 1:
            raise ValueError(f"the tokenizer has no single token for {token!r}")
        return ids[0]

    def _encode(self, text: str, control: bool) -> list[int]:
        # The model's tokenizer encodes text with control tokens off, as its encoder does,
        # so text that quotes a marker stays text.
        return list(self._tokenizer.encode(text, allow_special_tokens=control)) if text else []

    def get_stop_token_ids(self) -> list[int]:
        return [self._end]

    # --- rendering -------------------------------------------------------------------

    def render(self, messages, *, tools=None, add_generation_prompt=False) -> RenderedTokens:
        pieces: list[_Piece] = []
        if tools:
            pieces += _owned(_declaration(tools, dynamic=False), -1)
        effort = self.config.thinking_effort
        if self.config.thinking and effort is not None:
            pieces += _owned(
                _system_note("thinking-effort", _EFFORT_BODY.format(effort=effort)), -1
            )
        pieces += self._messages(_in_call_order(messages), sampled_calls=[])
        if add_generation_prompt:
            pieces += _owned(self._generation_prompt(), -1)
        return self._tokens(pieces, messages)

    def render_ids(self, messages, *, tools=None, add_generation_prompt=False) -> list[int]:
        rendered = self.render(messages, tools=tools, add_generation_prompt=add_generation_prompt)
        return rendered.token_ids

    def _generation_prompt(self) -> list[tuple[str, bool]]:
        channel = "think" if self.config.thinking else "response"
        return [*_open_tag("message", [("role", "assistant")]), *_open_tag(channel)]

    def _messages(self, indexed, *, sampled_calls) -> list[_Piece]:
        """Render ``(index, message)`` pairs as the encoder does, each owned by its index.

        A tool result names its tool by ``tool``, else ``name``, else the call in the same
        position of the latest assistant turn. ``sampled_calls`` stands in for that turn
        when the bridge extends a sampled reply that is not among ``messages``.
        """
        pieces: list[_Piece] = []
        calls: list[Any] | None = sampled_calls or None
        position = 0
        for index, message in indexed:
            if not isinstance(message, dict):
                raise TypeError(f"Kimi K3 messages must be dicts, not {type(message).__name__}")
            role = message.get("role")
            if role == "assistant":
                calls = message.get("tool_calls")
                position = 0
                pieces += self._assistant(message, index)
            elif role == "system" and message.get("tools"):
                pieces += _owned(_declaration(message["tools"], dynamic=True), index)
            elif role in ("user", "system"):
                attributes = [("role", role)]
                if message.get("name"):
                    attributes.append(("name", message["name"]))
                body = [*_open_tag("message", attributes), *_content(message.get("content"))]
                pieces += _owned([*body, *_close_tag("message"), (_END, True)], index)
            elif role == "tool":
                position += 1
                name = message.get("tool", message.get("name"))
                if name is None and calls is not None and position <= len(calls):
                    name = _function(calls[position - 1])["name"]
                if name is None:
                    raise ValueError(
                        "a Kimi K3 tool message needs its tool's name: give it `name`, or "
                        "answer a call of the previous assistant turn by position"
                    )
                attributes = [("role", "tool"), ("tool", name), ("index", position)]
                body = [*_open_tag("message", attributes), *_content(message.get("content"))]
                pieces += _owned([*body, *_close_tag("message"), (_END, True)], index)
            else:
                raise ValueError(f"Kimi K3 renders no {role!r} message")
        return pieces

    def _assistant(self, message, index: int) -> list[_Piece]:
        """An assistant turn. All of it after the generation prompt's tags is generated."""
        attributes = [("role", "assistant")]
        if message.get("name"):
            attributes.append(("name", message["name"]))
        prompt = _open_tag("message", attributes)
        body: list[tuple[str, bool]] = []
        if self.config.thinking:
            prompt += _open_tag("think")
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            if reasoning is not None and str(reasoning) != "":
                body.append((str(reasoning), False))
            body += [*_close_tag("think"), *_open_tag("response")]
        else:
            prompt += _open_tag("response")
        body += [*_content(message.get("content")), *_close_tag("response")]
        tool_calls = message.get("tool_calls")
        if tool_calls:
            body += _open_tag("tools")
            for position, call in enumerate(tool_calls, start=1):
                body += _call(_function(call), position)
            body += _close_tag("tools")
        body += [*_close_tag("message"), (_END, True)]
        return [*_owned(prompt, index), *_owned(body, index, generated=True)]

    def _tokens(self, pieces: list[_Piece], messages) -> RenderedTokens:
        ids: list[int] = []
        owners: list[int] = []
        generated: list[bool] = []
        for text, control, owner, sampled in pieces:
            encoded = self._encode(text, control)
            ids += encoded
            owners += [owner] * len(encoded)
            generated += [sampled] * len(encoded)
        return RenderedTokens(
            token_ids=ids,
            message_indices=owners,
            sampled_mask=generated,
            message_roles=[m.get("role") or "" for m in messages],
            message_tool_names=extract_message_tool_names(messages),
        )

    # --- parsing ---------------------------------------------------------------------

    def parse_response(self, token_ids, *, tools=None, prompt_ids=None) -> ParsedResponse:
        """Read a reply by its control tokens.

        The generation prompt opens the ``think`` channel, or ``response`` with thinking
        off, so the reply starts inside it. Reasoning is that channel's text, and it is
        open when its close never came. Content is the text of every ``response``
        channel, and of any text the model wrote outside a tag. Each ``call`` in a
        ``tools`` channel is one tool call, read by ``_read_call``.
        """
        ids = list(token_ids)
        if ids and ids[-1] == self._end:
            ids.pop()
        elements = self._elements(ids)
        # The reply ends at the message's first close; anything after it is ignored.
        message = self._find_close(elements, 0, "message")
        if message is not None:
            elements = elements[: message + 1]
        channel = self._prompt_channel(prompt_ids)
        at = 0
        reasoning = None
        if channel == "think":
            close = self._find_close(elements, 0, "think")
            if close is not None:
                reasoning, at = self._text(elements[:close]), close + 1
            elif message is not None:
                # A model that closes the message without closing ``think`` ends it there.
                reasoning, at = self._text(elements[:message]), message
            else:
                text = self._text(elements)
                return ParsedResponse(content="", reasoning_content=text, reasoning_complete=False)
        content: list[str] = []
        calls: list[ParsedToolCall] = []
        if channel == "response":
            end, at = self._response_end(elements, 0)
            content.append(self._text(elements[:end]))
        names = _extract_tool_names(tools)
        while at < len(elements):
            kind, value = elements[at]
            if kind == "text":
                if value.strip():
                    content.append(value)
                at += 1
            elif kind == "open" and _tag(value) == "response":
                end, after = self._response_end(elements, at + 1)
                content.append(self._text(elements[at + 1 : end]))
                at = after
            elif kind == "open" and _tag(value) == "tools":
                at = self._read_tools(elements, at + 1, calls, tools, names)
            elif kind == "close" and _tag(value) == "message":
                break
            else:
                at += 1
        return ParsedResponse(
            content="".join(content),
            reasoning_content=reasoning or None,
            tool_calls=calls,
            reasoning_complete=True,
        )

    def reasoning_tokens(self, completion_ids: list[int], parsed) -> int:
        """Count the reply's tokens before ``<|close|>think<|sep|>``, or before the
        message's close when that comes first, as ``parse_response`` reads it.

        It is all of them when the reasoning never closed, and 0 without reasoning.
        """
        if parsed.reasoning_complete is False:
            return len(completion_ids)
        if parsed.reasoning_content is None:
            return 0
        # Read tags as ``_elements`` does, by control token and decoded header, so a close
        # the model spelled with other tokens still counts.
        ids = list(completion_ids)
        for at, token in enumerate(ids):
            if token != self._close:
                continue
            end = at + 1
            while end < len(ids) and ids[end] not in self._markers:
                end += 1
            closed = end < len(ids) and ids[end] == self._sep
            if closed and _tag(self._decode(ids[at + 1 : end])) in ("think", "message"):
                return at
        return 0

    def _prompt_channel(self, prompt_ids) -> str | None:
        """The channel the prompt's last tag opened, as the reply continues inside it."""
        if not prompt_ids:
            return "think" if self.config.thinking else "response"
        for channel in ("think", "response"):
            tail = self._encode(_OPEN, True) + self._encode(channel, False)
            tail += self._encode(_SEP, True)
            if list(prompt_ids[-len(tail) :]) == tail:
                return channel
        return None

    def _elements(self, ids: list[int]) -> list[tuple[str, Any]]:
        """Split a reply into text, ``open`` and ``close`` tags, and broken markers.

        A tag's header runs from ``<|open|>`` or ``<|close|>`` to its ``<|sep|>``. A
        header that meets another marker or the end first is ``broken``, as is a stray
        ``<|sep|>`` or ``<|end_of_msg|>``. Text is kept as decoded runs of ordinary tokens.
        """
        elements: list[tuple[str, Any]] = []
        at = 0
        while at < len(ids):
            token = ids[at]
            if token in (self._open, self._close):
                end = at + 1
                while end < len(ids) and ids[end] not in self._markers:
                    end += 1
                if end < len(ids) and ids[end] == self._sep:
                    kind = "open" if token == self._open else "close"
                    elements.append((kind, self._decode(ids[at + 1 : end])))
                    at = end + 1
                else:
                    elements.append(("broken", self._decode(ids[at:end])))
                    at = end
            elif token in self._markers:
                elements.append(("broken", self._decode([token])))
                at += 1
            else:
                end = at
                while end < len(ids) and ids[end] not in self._markers:
                    end += 1
                elements.append(("text", self._decode(ids[at:end])))
                at = end
        return elements

    def _decode(self, ids: list[int]) -> str:
        # Without keyword arguments the model's tokenizer decodes with tiktoken directly,
        # control tokens included. Any keyword sends it through transformers' slow path.
        return self._tokenizer.decode(ids)

    @staticmethod
    def _find_close(elements, start: int, tag: str) -> int | None:
        return next(
            (
                at
                for at in range(start, len(elements))
                if elements[at][0] == "close" and _tag(elements[at][1]) == tag
            ),
            None,
        )

    def _response_end(self, elements, start: int) -> tuple[int, int]:
        """Where a ``response`` channel's text ends, and where reading resumes after it.

        The channel ends at its close. A model that never closes it ends it with the
        message's close, which is left for the caller to read, or with the reply.
        """
        close = self._find_close(elements, start, "response")
        message = self._find_close(elements, start, "message")
        if close is not None and (message is None or close < message):
            return close, close + 1
        end = message if message is not None else len(elements)
        return end, end

    @staticmethod
    def _text(elements) -> str:
        """The text of a channel as the model wrote it, markers included."""
        return "".join(_as_written(kind, value) for kind, value in elements)

    def _read_tools(self, elements, at: int, calls, tools, names) -> int:
        """Read the calls of a ``tools`` channel from ``at``, returning where it ended."""
        while at < len(elements):
            kind, value = elements[at]
            if kind == "text" and not value.strip():
                at += 1
            elif kind == "close" and _tag(value) == "tools":
                return at + 1
            elif kind == "close" and _tag(value) == "message":
                # A model that never closes the channel ends it with the message's close.
                return at
            elif kind == "open" and _tag(value) == "call":
                close = self._find_close(elements, at + 1, "call")
                if close is None:
                    # Only a reply that ran out cuts a call off. One whose channel or
                    # message closed after it broke the call's structure instead.
                    ends = [self._find_close(elements, at + 1, tag) for tag in ("tools", "message")]
                    later = min((end for end in ends if end is not None), default=None)
                    if later is not None:
                        calls.append(
                            ParsedToolCall(
                                raw=self._text(elements[at:later]),
                                status=ToolCallParseStatus.MALFORMED_STRUCTURE,
                            )
                        )
                        at = later
                        continue
                end = close if close is not None else len(elements)
                calls.append(_read_call(elements[at:end], closed=close is not None, names=names))
                at = end + 1
            else:
                # Anything else in the channel cannot be told apart from a broken call.
                rest = elements[at:]
                close = self._find_close(elements, at, "tools")
                if close is not None:
                    rest = elements[at:close]
                calls.append(
                    ParsedToolCall(
                        raw=self._text(rest), status=ToolCallParseStatus.MALFORMED_STRUCTURE
                    )
                )
                return len(elements) if close is None else close + 1
        return at

    # --- bridging --------------------------------------------------------------------

    def prepare_extension(self, previous_messages, new_messages, tools):
        """Order and name new tool results by the previous assistant turn's call IDs.

        This is the encoder's own step, applied to the results that answer the turn
        before them, since the bridge does not render that turn again.
        """
        previous = previous_messages[-1] if previous_messages else None
        if not isinstance(previous, dict) or previous.get("role") != "assistant":
            return list(new_messages)
        return [message for _, message in _in_call_order([previous, *new_messages])[1:]]

    def bridge_to_next_turn(
        self, previous_prompt_ids, previous_completion_ids, new_messages, *, tools=None
    ) -> RenderedTokens | None:
        """Return the sampled turn as it was, then the new messages as the encoder writes them.

        A turn cut off at the token limit gets the ``<|end_of_msg|>`` that ends every
        message. The bridge declines, and the caller renders in full, unless every new
        message is a tool result or a user or system message. A tool result that still
        has no name after ``prepare_extension`` takes the name of the sampled call in its
        position, as the encoder names a result by position.
        """
        if not previous_completion_ids or not new_messages:
            return None
        if any(m.get("role") not in ("tool", "user", "system") for m in new_messages):
            return None
        closed = list(previous_completion_ids)
        if closed[-1] != self._end:
            closed.append(self._end)
        sampled = [
            {"function": {"name": call.name}}
            for call in self.parse_response(
                closed, tools=tools, prompt_ids=previous_prompt_ids
            ).tool_calls
            if call.name
        ]
        try:
            pieces = self._messages(enumerate(new_messages), sampled_calls=sampled)
        except ValueError:
            return None
        pieces += _owned(self._generation_prompt(), -1)
        added = self._tokens(pieces, new_messages).token_ids
        ids = [*previous_prompt_ids, *closed, *added]
        return RenderedTokens(
            token_ids=ids, message_indices=[-1] * len(ids), sampled_mask=[False] * len(ids)
        )


# --- the encoder's pieces -------------------------------------------------------------


def _owned(pieces, owner: int, *, generated: bool = False) -> list[_Piece]:
    return [(text, control, owner, generated) for text, control in pieces]


def _open_tag(tag: str, attributes=()) -> list[tuple[str, bool]]:
    pieces = [(_OPEN, True), (tag, False)]
    for key, value in attributes:
        escaped = str(value).replace("&", "&amp;").replace('"', "&quot;")
        pieces += [(f" {key}", False), ('="', False), (escaped, False), ('"', False)]
    return [*pieces, (_SEP, True)]


def _close_tag(tag: str) -> list[tuple[str, bool]]:
    return [(_CLOSE, True), (tag, False), (_SEP, True)]


def _system_note(kind: str, body: str) -> list[tuple[str, bool]]:
    return [
        *_open_tag("message", [("role", "system"), ("type", kind)]),
        (body.strip(), False),
        *_close_tag("message"),
        (_END, True),
    ]


def _declaration(tools, *, dynamic: bool) -> list[tuple[str, bool]]:
    header = _DYNAMIC_TOOLS_HEADER if dynamic else _TOOLS_HEADER
    return [
        *_open_tag("message", [("role", "system"), ("type", "tool-declare")]),
        (f"{header}{_compact(_sorted(tools))}\n```", False),
        *_close_tag("message"),
        (_END, True),
    ]


def _content(content) -> list[tuple[str, bool]]:
    """Message content as text pieces. The cookbook does not render Kimi K3 images."""
    if content is None:
        return []
    if isinstance(content, str):
        return [(content, False)]
    pieces = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "text":
            raise ValueError("Kimi K3 renders only text content parts")
        pieces.append((str(part["text"]), False))
    return pieces


def _function(call) -> dict:
    return call.get("function", call)


def _call(function, position: int) -> list[tuple[str, bool]]:
    """One call, its arguments read as the encoder's ``normalize_tool_arguments`` reads them."""
    pieces = _open_tag("call", [("tool", function["name"]), ("index", position)])
    arguments = function.get("arguments")
    block = None
    if isinstance(arguments, dict):
        triples = [(str(k), _type(v), _value(v)) for k, v in arguments.items()]
    elif arguments is None or arguments == "":
        triples = []
    elif isinstance(arguments, str):
        try:
            triples = _top_level(arguments)
        except ValueError:
            triples, block = [], arguments
    else:
        raise TypeError("Kimi K3 tool call arguments must be a dict or a JSON object string")
    if block is not None:
        pieces += [*_open_tag("json", [("type", "object")]), (block, False), *_close_tag("json")]
    for key, kind, text in triples:
        pieces += _open_tag("argument", [("key", key), ("type", kind)])
        pieces += [(text, False), *_close_tag("argument")]
    return [*pieces, *_close_tag("call")]


def _type(value) -> str:
    if isinstance(value, bool):
        return "boolean"
    if value is None:
        return "null"
    if isinstance(value, int | float):
        return "number"
    if isinstance(value, str):
        return "string"
    return "object" if isinstance(value, dict) else "array"


def _value(value) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _top_level(text: str) -> list[tuple[str, str, str]]:
    """Read a JSON object one level deep, keeping each non-string value's own spelling.

    A string value is its decoded text, and any other value is its JSON exactly as
    written, so ``1e2`` stays ``1e2``. Anything after the closing brace is ignored.
    Raises ``ValueError`` unless the text opens with an object.
    """
    decoder = json.JSONDecoder(strict=False)
    at = _skip(text, 0)
    if text[at : at + 1] != "{":
        raise ValueError("JSON arguments must be an object")
    at = _skip(text, at + 1)
    if at >= len(text):
        raise ValueError("unexpected end of the JSON object")
    found: list[tuple[str, str, str]] = []
    if text[at] == "}":
        return found
    while True:
        key, at = _decode_at(decoder, text, at)
        if not isinstance(key, str):
            raise ValueError("a JSON object key must be a string")  # noqa: TRY004 - the caller falls back on ValueError
        at = _skip(text, at)
        if text[at : at + 1] != ":":
            raise ValueError("expected ':'")
        at = _skip(text, at + 1)
        start = at
        value, at = _decode_at(decoder, text, at)
        found.append((key, _type(value), value if isinstance(value, str) else text[start:at]))
        at = _skip(text, at)
        mark = text[at : at + 1]
        at = _skip(text, at + 1)
        if mark == "}":
            return found
        if mark != ",":
            raise ValueError("expected '}' or ','")


def _skip(text: str, at: int) -> int:
    while at < len(text) and text[at] in " \t\n\r":
        at += 1
    return at


def _decode_at(decoder, text: str, at: int):
    try:
        return decoder.raw_decode(text, idx=at)
    except json.JSONDecodeError as error:
        raise ValueError(str(error)) from error


def _sorted(value):
    if isinstance(value, dict):
        return {key: _sorted(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sorted(item) for item in value]
    return value


def _compact(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _in_call_order(messages):
    """The encoder's ``normalize_xtml_tool_result_messages``, as ``(index, message)`` pairs.

    The index is each message's position in ``messages``, which is left unchanged.

    Each run of tool results is sorted into the order of the latest assistant turn's
    calls, matched by ``tool_call_id`` to each call's ``id``, and each result takes its
    call's name. A run with a result that matches no call is left as it came.
    """
    result: list[tuple[int, Any]] = []
    positions: dict[str, tuple[int, Any]] = {}
    at = 0
    while at < len(messages):
        message = messages[at]
        if isinstance(message, dict) and message.get("role") == "assistant":
            positions = {}
            for position, call in enumerate(message.get("tool_calls") or [], start=1):
                if isinstance(call, dict) and call.get("id") is not None:
                    function = call.get("function")
                    name = function.get("name") if isinstance(function, dict) else call.get("name")
                    positions.setdefault(str(call["id"]), (position, name))
        if not (isinstance(message, dict) and message.get("role") == "tool"):
            result.append((at, message))
            at += 1
            continue
        run = []
        while (
            at < len(messages)
            and isinstance(messages[at], dict)
            and messages[at].get("role") == "tool"
        ):
            answer = messages[at]
            call_id = answer.get("tool_call_id", answer.get("id"))
            match = positions.get(str(call_id)) if call_id is not None else None
            run.append((match, at, answer))
            at += 1
        if any(match is None for match, _, _ in run):
            result += [(index, answer) for _, index, answer in run]
            continue
        for (_, name), index, answer in sorted(run, key=lambda item: (item[0][0], item[1])):
            if name is not None:
                answer = {**answer, "tool": name}
                if "name" in answer:
                    answer["name"] = name
            result.append((index, answer))
    return result


# --- reading a call ---------------------------------------------------------------------


def _tag(header: str) -> str:
    return header.split(" ", 1)[0]


def _attributes(header: str) -> dict[str, str] | None:
    """A header's attributes, unescaped, or ``None`` unless it is only well-formed ones."""
    rest = header[len(_tag(header)) :]
    found: dict[str, str] = {}
    at = 0
    while (attribute := _ATTRIBUTE.match(rest, at)) is not None:
        if attribute[1] in found:
            return None
        found[attribute[1]] = attribute[2].replace("&quot;", '"').replace("&amp;", "&")
        at = attribute.end()
    return found if at == len(rest) else None


def _as_written(kind: str, value: str) -> str:
    if kind == "open":
        return f"{_OPEN}{value}{_SEP}"
    if kind == "close":
        return f"{_CLOSE}{value}{_SEP}"
    return value


def _read_call(elements, *, closed: bool, names) -> ParsedToolCall:
    """Read one ``call`` block, from its opening tag up to its close.

    A ``string`` argument, the type the encoder writes for a string, is its text as
    written. An argument of any other type is the JSON it holds, and its text where it
    is not JSON, for the tool to judge. A ``json`` block holds the whole arguments
    object. A block cut off before its close is ``unclosed_block``. One holding
    anything but complete, distinctly keyed arguments, or a single ``json`` block, is
    ``malformed_structure``, and is never read in part.
    """
    raw = "".join(_as_written(kind, value) for kind, value in elements)
    if closed:
        raw += f"{_CLOSE}call{_SEP}"
    header = _attributes(elements[0][1])
    if not closed:
        return ParsedToolCall(raw=raw, status=ToolCallParseStatus.UNCLOSED_BLOCK)
    malformed = ParsedToolCall(raw=raw, status=ToolCallParseStatus.MALFORMED_STRUCTURE)
    if header is None:
        return malformed
    name = header.get("tool")
    arguments: dict[str, Any] = {}
    block: str | None = None
    at = 1
    while at < len(elements):
        kind, value = elements[at]
        if kind == "text" and not value.strip():
            at += 1
            continue
        tag = _tag(value) if kind == "open" else None
        if tag not in ("argument", "json") or block is not None:
            return malformed
        attributes = _attributes(value)
        if attributes is None:
            return malformed
        # The value is one run of text, or none, and then the tag's own close.
        body, end = "", at + 1
        if end < len(elements) and elements[end][0] == "text":
            body, end = elements[end][1], end + 1
        if end >= len(elements) or elements[end] != ("close", tag):
            return malformed
        if tag == "json":
            if arguments:
                return malformed
            block = body
        else:
            key = attributes.get("key")
            if key is None or key in arguments:
                return malformed
            kind_of = attributes.get("type", "string")
            arguments[key] = body if kind_of == "string" else _json_or_text(body)
        at = end + 1
    if not name:
        return ParsedToolCall(raw=raw, status=ToolCallParseStatus.MISSING_NAME)
    status = ToolCallParseStatus.OK
    if block is not None:
        parsed = _json_or_text(block)
        if not isinstance(parsed, dict):
            return ParsedToolCall(
                raw=raw, name=name, arguments=block, status=ToolCallParseStatus.INVALID_JSON
            )
        arguments = parsed
    if names is not None and name not in names:
        # Read whole, so its message stands; the status says the tool is undeclared.
        status = ToolCallParseStatus.UNKNOWN_TOOL
    return ParsedToolCall(raw=raw, name=name, arguments=arguments, status=status)


def _json_or_text(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text
