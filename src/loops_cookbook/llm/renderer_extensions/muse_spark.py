"""The cookbook's renderer for Muse Spark Open: its own rendering, parser and bridge.

Prime has no renderer for this format. This renderer writes the same tokens as the
model's chat template at the revision the contract tests pin, and marks the tokens the
model samples as the template's generation tags do. An assistant turn is a run of
messages, each written as ``<|start|>assistant to=<recipient><|message|>...``. The
recipient ``self`` marks reasoning, and ``commentary`` and ``user`` mark text. Any other
recipient marks a tool call, written as ``<atem:function_calls>``. Messages within a
turn end in ``<|eom|>``, and the turn ends in ``<|eot|>``.

The template escapes every piece of caller text, so no text spells ``<|``. The rendered
text is therefore tokenized in one pass, as the template's text is, and each control
token in it is one the template wrote.

The template also takes tool namespaces, written as
``{"type": "namespace", "name": "shell", "tools": [<function tools>]}``. It declares a
namespace's function ``run`` as ``shell.run``, and the model calls it by that name. A
parsed call keeps that name, as vLLM's Muse tool parser does, and its arguments are
typed by ``run``'s parameters.

The template defaults ``current_date`` to today. This renderer fixes it when it is
built, so set it in ``renderer_chat_template_kwargs`` to keep a run's prompts the same
across restarts. An empty ``current_date`` leaves the date out, as the template does.
"""

from __future__ import annotations

import bisect
import html
import json
import re
from collections.abc import Mapping
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict
from renderers.base import (
    ParsedResponse,
    ParsedToolCall,
    RenderedTokens,
    ToolCallParseStatus,
    extract_message_tool_names,
)

from loops_cookbook.llm.prime import PrimeRenderer
from loops_cookbook.llm.renderer_extensions.arguments import read_argument, tool_parameters

_START, _MESSAGE, _EOM, _EOT, _END = (
    "<|start|>",
    "<|message|>",
    "<|eom|>",
    "<|eot|>",
    "<|end_of_text|>",
)
_BOS = "<|begin_of_text|>"
_HEADER = re.compile(r" to=([^<]*)<\|message\|>")
_OPEN, _CLOSE = "<atem:function_calls>", "</atem:function_calls>"
_CALLS = re.compile(r"\s*<atem:function_calls>(.*?)</atem:function_calls>\s*", re.DOTALL)
_INVOKE = re.compile(r'\s*<atem:invoke name="([^"]*)">(.*?)</atem:invoke>\s*', re.DOTALL)
# The template writes a value as it is. So a value ends only at a closing tag that is
# followed by the next parameter or by the invocation's end, as the template writes them.
_PARAMETER = re.compile(
    r'\s*<atem:parameter name="([^"]*)">(.*?)</atem:parameter>'
    r'(?=\s*(?:<atem:parameter name="|</atem:invoke>|\Z))',
    re.DOTALL,
)
_EFFORT = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}
_DEFERRED_FUNCTION = "[deferred: use tool_search to load full schema]"
_DEFERRED_NAMESPACE = "[deferred: use tool_search to discover functions]"
_DEFERRED_NAMESPACE_NAME_ONLY = "[deferred: use tool_search to load descriptions and schemas]"
_TOOLS_INTRO = (
    "In this environment you have access to a set of tools you can use to answer the "
    "user's question.\n\n"
    'You can invoke a function by writing a "<atem:function_calls>" block like the '
    "following as part of your reply to the user:\n"
    '<atem:function_calls>\n<atem:invoke name="$FUNCTION_NAME">\n'
    '<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>\n...\n'
    "</atem:invoke>\n</atem:function_calls>\n\n"
    "String and scalar parameters should be specified as is, while lists and objects "
    "should use JSON format. Note that spaces for string values are not stripped. The "
    "output is not expected to be valid XML and is parsed with regular expressions.\n"
    "Here are the functions available in JSONSchema format:\n"
)
_TOOLS_EXAMPLES = (
    "\n\nHere are examples of how to call functions in the tool set. To make parallel "
    "tool calls, emit each call as its own message (one tool call per message) in "
    "consecutive messages, as shown below:\n"
    "(If the tool namespace is not specified, invoke the function directly as "
    "`example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)"
    "\n\n"
    "to=example_tool_name_1.example_function_name_1\n\n"
    '<atem:function_calls>\n<atem:invoke name="example_tool_name_1.example_function_name_1">\n'
    '<atem:parameter name="example_parameter_1">value_1</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls>\n\n"
    "to=example_tool_name_2.example_function_name_2\n\n"
    '<atem:function_calls>\n<atem:invoke name="example_tool_name_2.example_function_name_2">\n'
    '<atem:parameter name="example_parameter_2">This is the value for the second parameter\n'
    'that can span\n"multiple" lines\n</atem:parameter>\n'
    '<atem:parameter name="example_parameter_3">value_3</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls>"
)
_SELF = '- "self": private reasoning and tool planning.\n'
_COMMENTARY = (
    '- "commentary": user-visible intermediate updates while the assistant will continue '
    "working, including messages sent to the user before or between tool calls.\n"
)
_TOOL = '- "tool" or "[tool name]": the name of the tool to call.\n'
_USER = (
    '- "user": messages that end the assistant turn, such as a completed response or '
    "clarification question that waits for the user's reply; do not use for pre-tool "
    "updates or partial responses.\n"
)
_MEDIA = (
    "image", "input_image", "image_url", "video", "input_video", "video_url",
    "audio", "input_audio", "audio_url",
)  # fmt: skip
_TEXT_PARTS = ("text", "input_text", "output_text")


class MuseSparkRendererConfig(BaseModel):
    """The template's options, as ``renderer_chat_template_kwargs`` sets them."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reasoning_effort: Literal["low", "medium", "high", "xhigh"] = "xhigh"
    cutoff_date: str = "2026-01-04"
    current_date: str | None = None
    """The date the system prompt states. ``None`` is the day the renderer is built, and
    an empty string leaves the date out."""
    deferred_render_mode: Literal["tool_name_and_description", "tool_name_only"] = (
        "tool_name_and_description"
    )


def renderer(tokenizer, chat_template_kwargs):
    """Build the renderer for Muse Spark Open, which the cookbook selects for it."""
    built = MuseSparkRenderer(tokenizer, MuseSparkRendererConfig(**dict(chat_template_kwargs)))
    return PrimeRenderer(built, prepare_extension=built.prepare_extension)


class MuseSparkRenderer:
    """Renders, parses and bridges Muse Spark Open conversations as its template does."""

    reads_calls_whole = True  # a block is read whole or reported, never in part
    is_multimodal = False  # renderers.base.is_multimodal honours this.
    renders_tool_namespaces = True  # the template declares a namespace's functions
    # vLLM's Muse reasoning parser never starts a structured output's grammar on an
    # answer to the user, so the sampler would leave the answer unconstrained.
    supports_structured_outputs = False

    def __init__(self, tokenizer, config: MuseSparkRendererConfig | None = None):
        self._tokenizer = tokenizer
        self.config = config or MuseSparkRendererConfig()
        current = self.config.current_date
        # The template's own fallback is today's local date.
        today = datetime.now().astimezone().date().isoformat()
        self._current_date = today if current is None else current
        self._stops = [self._id(_EOT), self._id(_END)]

    def _id(self, token):
        [token_id] = self._tokenizer.encode(token, add_special_tokens=False)
        return token_id

    def get_stop_token_ids(self):
        return list(self._stops)

    # --- rendering --------------------------------------------------------------------

    def render(self, messages, *, tools=None, add_generation_prompt=False) -> RenderedTokens:
        """Render as the template does, marking the tokens in its generation tags."""
        if not messages:
            raise ValueError("No messages provided.")
        messages = [_with_arguments_decoded(message) for message in messages]
        writer = _Writer()
        writer.write(_BOS, -1)
        rest = list(enumerate(messages))
        instructions, owner = None, -1
        if messages[0].get("role") in ("system", "developer"):
            instructions = _strength(_content(messages[0].get("content")))
            rest, owner = rest[1:], 0
        system = self._system(instructions, tools)
        writer.write(f"{_START}system{_MESSAGE}{system}{_EOT}", owner)
        for position, (index, message) in enumerate(rest):
            following = rest[position + 1][1].get("role") if position + 1 < len(rest) else None
            self._message(writer, messages, index, message, following)
        if add_generation_prompt:
            writer.write(_START + "assistant", -1)
        return self._tokens(writer, messages)

    def _system(self, instructions: str | None, tools) -> str:
        parts = [
            "You are a helpful AI assistant.",
            f"Knowledge cutoff: {self.config.cutoff_date}.",
        ]
        if self._current_date:
            parts.append(f"Current date: {self._current_date}.")
        if instructions:
            parts.append(instructions)
        if tools:
            parts.append(self._tool_definitions(tools).strip())
        if "reasoning strength:" not in (instructions or "").lower():
            parts.append(f"Reasoning strength: {_EFFORT[self.config.reasoning_effort]}.")
        parts.append(_recipients(tools).strip())
        return "\n\n".join(parts)

    def _tool_definitions(self, tools) -> str:
        """The template's ``render_tool_defs``: tool metadata, then one line per function."""
        name_only = self.config.deferred_render_mode == "tool_name_only"
        metadata, functions, loose = "", "", False
        for tool in tools:
            if tool.get("type") == "namespace":
                deferred = bool(tool.get("defer_loading"))
                description = tool.get("description") or ""
                members = tool.get("tools") or []
                flags = [_function_of(member).get("defer_loading", _UNSET) for member in members]
                some_deferred = any(flag is not False for flag in flags)
                some_eager = any(flag is False for flag in flags)
                if deferred:
                    description = (
                        _DEFERRED_NAMESPACE_NAME_ONLY
                        if name_only
                        else (description + " " if description else "") + _DEFERRED_NAMESPACE
                    )
                metadata += (
                    '\n{"name": ' + _escape(_json(tool.get("name"))) + ', "description": '
                    + _escape(_json(description))
                    + (', "has_deferred_functions": true}' if deferred else "}")
                )  # fmt: skip
                for member, flag in zip(members, flags, strict=True):
                    function = _function_of(member)
                    eager = some_deferred and some_eager and flag is False
                    if not deferred or eager or name_only:
                        functions += self._function_line(
                            f"{tool.get('name')}.{function.get('name')}",
                            function,
                            (not eager) if deferred else (flag is not _UNSET and bool(flag)),
                        )
            else:
                function = _function_of(tool)
                metadata += "" if loose else '\n{"name": "", "description": ""}'
                loose = True
                functions += self._function_line(
                    function.get("name"), function, bool(function.get("defer_loading"))
                )
        return (
            _TOOLS_INTRO + "// Tool metadata" + metadata + "\n// Function schemas" + functions
            + _TOOLS_EXAMPLES
        )  # fmt: skip

    def _function_line(self, name, function: Mapping[str, Any], deferred: bool) -> str:
        """The template's ``fn_line`` for one function."""
        description = function.get("description") or ""
        if deferred:
            name_only = self.config.deferred_render_mode == "tool_name_only"
            description = ("" if name_only else description + " ") + _DEFERRED_FUNCTION
            return (
                '\n{"name": ' + _escape(_json(name)) + ', "description": '
                + _escape(_json(description)) + ', "defer_loading": true}'
            )  # fmt: skip
        parameters = function.get("parameters") or {}
        if isinstance(parameters, Mapping) and not parameters:
            written = '{"type": "object", "properties": {}, "additionalProperties": false}'
        elif isinstance(parameters, Mapping) and "additionalProperties" not in parameters:
            written = _json(parameters)[:-1] + ', "additionalProperties": false}'
        else:
            written = _json(parameters)
        return (
            '\n{"name": ' + _escape(_json(name)) + ', "description": '
            + _escape(_json(description)) + ', "parameters": ' + _escape(written) + "}"
        )  # fmt: skip

    def _message(self, writer, messages, index, message, following) -> None:
        role = message.get("role")
        if role in ("system", "developer"):
            body = _content(message.get("content"))
            writer.write(f"{_START}{role}{_MESSAGE}{body}{_EOT}", index)
        elif role == "user":
            body = _timestamp(message) + _content(message.get("content"))
            writer.write(f"{_START}user{_MESSAGE}{body}{_EOT}", index)
        elif role == "tool":
            name = _result_name(messages, message)
            writer.write(_tool_result(name, _content(message.get("content"))), index)
        elif role == "assistant":
            writer.write(_START + "assistant", index)
            end = _EOM if following == "assistant" else _EOT
            writer.write(_assistant(message, end), index, sampled=True)
        else:
            # The template writes nothing for another role, so it is refused, not dropped.
            raise ValueError(f"Muse Spark Open's template does not write a {role!r} message")

    def _tokens(self, writer: _Writer, messages) -> RenderedTokens:
        """Tokenize the rendered text in one pass, as the template's text is tokenized."""
        encoding = self._tokenizer(
            writer.text(), add_special_tokens=False, return_offsets_mapping=True
        )
        owners, sampled = writer.attribute(encoding["offset_mapping"])
        return RenderedTokens(
            token_ids=list(encoding["input_ids"]),
            message_indices=owners,
            sampled_mask=sampled,
            is_content=[],
            message_roles=[message.get("role") or "" for message in messages],
            message_tool_names=extract_message_tool_names(list(messages)),
        )

    # --- parsing ----------------------------------------------------------------------

    def parse_response(self, token_ids, *, tools=None, prompt_ids=None):
        """Parse the turn's messages after the prompt's ``<|start|>assistant``.

        Reasoning is every ``self`` message, and content is every ``commentary`` and
        ``user`` message. Each other message is one tool call. Its arguments are read as
        the template wrote them, using ``arguments.read_argument``. The template writes a
        string or number as it is, and a boolean, null, list or object as JSON. Text that
        no declared type can read stays the text, and the tool accepts or refuses it.
        """
        text = self._tokenizer.decode(token_ids, skip_special_tokens=False)
        reasoning = []
        content = []
        calls = []
        reasoning_open = False
        for message in text.split(_START):
            header = _HEADER.match(message.removeprefix("assistant"))
            if header is None:
                stray = message.removeprefix("assistant")
                if stray.removesuffix(_EOM).removesuffix(_EOT).removesuffix(_END).strip():
                    # Text without a recipient is no message the template writes, so it
                    # is reported rather than dropped.
                    calls.append(
                        ParsedToolCall(raw=message, status=ToolCallParseStatus.MALFORMED_STRUCTURE)
                    )
                continue
            recipient = header.group(1).strip()
            body = message.removeprefix("assistant")[header.end() :]
            closed = body.endswith((_EOM, _EOT, _END))
            body = body.removesuffix(_EOM).removesuffix(_EOT).removesuffix(_END)
            # Reasoning is open only while an unclosed self message is the last one.
            reasoning_open = recipient == "self" and not closed
            if recipient == "self":
                reasoning.append(body)
            elif recipient in ("commentary", "user"):
                content.append(body)
            else:
                calls.append(_tool_call(recipient, body, tools))
        return ParsedResponse(
            content="\n\n".join(content).strip(),
            reasoning_content="\n\n".join(reasoning).strip() or None,
            tool_calls=calls,
            reasoning_complete=not reasoning_open,
        )

    # --- continuing a sampled turn ----------------------------------------------------

    def prepare_extension(self, previous_messages, new_messages, tools):
        """Name each nameless tool result by its ``tool_call_id``, as the template does.

        The template takes the name of the last call with that ID anywhere in the
        conversation. A result whose ID matches no call is left for the bridge to name.
        That happens when the turn's calls did not parse, because such a turn has no
        calls.
        """
        del tools  # the template names a result from the calls, not the declarations
        names = {}
        for message in previous_messages:
            for call in message.get("tool_calls") or []:
                if call.get("id") is not None:
                    names[call["id"]] = (call.get("function") or {}).get("name")
        prepared = []
        for message in new_messages:
            name = names.get(message.get("tool_call_id"))
            if message.get("role") == "tool" and not message.get("name") and name:
                message = {**message, "name": name}
            prepared.append(message)
        return prepared

    def bridge_to_next_turn(
        self, previous_prompt_ids, previous_completion_ids, new_messages, *, tools=None
    ):
        """Return the sampled turn as it was, then the new messages as the template writes them.

        A turn cut off at the token limit gets the ``<|eot|>`` that the template ends a
        turn with, as Prime's renderers close one in ``trim_to_turn_close``. Its call
        did not parse, so the gateway only continues from its sampled tokens. The bridge
        declines, and the caller renders in full, unless every new message is a tool
        result or a user, system or developer message.

        A result still without a ``name`` after ``prepare_extension`` matches no call
        in the conversation, so it takes its ``tool_call_id``, as the template writes
        it. A result with neither declines the bridge, as the template refuses it.
        """
        if not previous_completion_ids:
            return None
        closed = (
            previous_completion_ids
            if previous_completion_ids[-1] in self._stops
            else [*previous_completion_ids, self._stops[0]]
        )
        writer = _Writer()
        for index, message in enumerate(new_messages):
            role = message.get("role")
            if role not in ("tool", "user", "system", "developer"):
                return None
            if role == "tool":
                name = message.get("name") or message.get("tool_call_id")
                if not name:
                    return None
                message = {**message, "name": name}
            self._message(writer, new_messages, index, message, None)
        writer.write(_START + "assistant", -1)
        added = self._tokenizer.encode(writer.text(), add_special_tokens=False)
        ids = [*previous_prompt_ids, *closed, *added]
        return RenderedTokens(
            token_ids=ids,
            message_indices=[-1] * len(ids),
            sampled_mask=[False] * len(ids),
        )


class _Unset:
    """A key the template sees as undefined."""


_UNSET = _Unset()


class _Writer:
    """Collects the rendered text with each character's owner and sampled flag."""

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._starts: list[int] = []
        self._owners: list[tuple[int, bool]] = []
        self._length = 0

    def write(self, text: str, owner: int, *, sampled: bool = False) -> None:
        if text:
            self._parts.append(text)
            self._starts.append(self._length)
            self._owners.append((owner, sampled))
            self._length += len(text)

    def text(self) -> str:
        return "".join(self._parts)

    def attribute(self, offsets) -> tuple[list[int], list[bool]]:
        """Give each token the owner and flag of the text where it starts."""
        owners, sampled = [], []
        for start, _ in offsets:
            owner, flag = self._owners[max(bisect.bisect_right(self._starts, start) - 1, 0)]
            owners.append(owner)
            sampled.append(flag)
        return owners, sampled


def _assistant(message: Mapping[str, Any], end: str) -> str:
    """The template's generation block for one message, after its ``<|start|>assistant``."""
    out, start = "", ""
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if reasoning:
        out += f"{start} to=self{_MESSAGE}{_escape(str(reasoning))}{_EOM}"
        start = _START + "assistant"
    body = _content(message.get("content"))
    calls = message.get("tool_calls") or []
    if calls:
        if body:
            out += f"{start} to=commentary{_MESSAGE}{body}{_EOM}"
            start = _START + "assistant"
        for number, call in enumerate(calls):
            function = call.get("function") or {}
            out += f"{start} to={_escape_header(str(function.get('name')))}{_MESSAGE}"
            start = _START + "assistant"
            out += _atem(function) + (end if number == len(calls) - 1 else _EOM)
    elif body or not reasoning:
        recipient = message.get("recipient") or "user"
        if recipient == "user":
            end_turn = True
        elif recipient in ("self", "commentary"):
            end_turn = False
        else:
            end_turn = bool(message.get("end_turn"))
        out += f"{start} to={_escape_header(str(recipient))}{_MESSAGE}{body}"
        out += _EOT if end_turn else _EOM
    return out


def _atem(function: Mapping[str, Any]) -> str:
    """The template's ``render_atem``: one call's block, each value as the template writes it."""
    arguments = function.get("arguments")
    if not isinstance(arguments, Mapping):
        raise TypeError("Muse Spark tool-call arguments must be an object")
    name = _escape_attribute(str(function.get("name")))
    out = f'<atem:function_calls>\n<atem:invoke name="{name}">\n'
    for key, value in arguments.items():
        key = _escape_attribute(str(key))
        out += f'<atem:parameter name="{key}">{_value(value)}</atem:parameter>\n'
    return out + "</atem:invoke>\n</atem:function_calls>"


def _value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, Mapping | list | tuple):
        return _escape(_json(value))
    return _escape(str(value))


def _recipients(tools) -> str:
    """The template's ``render_valid_recipients``."""
    recipients = ['"self"', '"commentary"']
    out = "Use the appropriate recipient for each message:\n\n" + _SELF + _COMMENTARY
    if tools:
        first, namespaces = None, []
        for tool in tools:
            if tool.get("type") == "namespace":
                namespaces.append(f'"{_escape_header(str(tool.get("name")))}.*"')
            elif first is None:
                first = _function_of(tool).get("name")
        if first is not None:
            recipients.append(f'"[func_name] (e.g., {_escape_header(str(first))})"')
        recipients += namespaces
        out += _TOOL
    recipients.append('"user"')
    return out + _USER + "\n# Valid recipients: " + ", ".join(recipients) + "."


def _function_of(tool: Mapping[str, Any]) -> Mapping[str, Any]:
    return tool.get("function", tool)


def _result_name(messages, message) -> str:
    """The template's name for a tool result: its own, else the last call with its ID."""
    name = message.get("name")
    if name:
        return str(name)
    call_id = message.get("tool_call_id")
    found = call_id or ""
    if call_id is not None:
        for earlier in messages:
            for call in earlier.get("tool_calls") or []:
                if call.get("id") == call_id:
                    found = (call.get("function") or {}).get("name")
    if not found:
        raise ValueError("tool message has no name and no matching tool_call_id")
    return str(found)


def _tool_result(name: str, body: str) -> str:
    return (
        f"{_START}tool {_escape_header(name)}{_MESSAGE}"
        f'<tool_output name="{_escape_attribute(name)}">\n{body}\n</tool_output>{_EOT}'
    )


def _timestamp(message: Mapping[str, Any]) -> str:
    stamp = message.get("timestamp")
    if not (message.get("render_timestamp") and stamp):
        return ""
    if isinstance(stamp, str):
        return f"[{_escape_header(stamp)}] "
    if hasattr(stamp, "strftime"):
        return f"[{stamp.strftime('%a %Y-%m-%d %H:%M %Z').strip()}] "
    return ""


def _content(content) -> str:
    """The template's ``render_content`` for text: each text part, escaped.

    The template writes nothing for a part it does not know, such as a tool's ``output``
    or ``tool_reference`` part, and fails on a plain string in a list. So those are
    refused rather than dropped.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return _escape(content)
    out = ""
    for part in content:
        if not isinstance(part, dict):
            raise TypeError("MuseSparkRenderer renders content parts as dicts, not plain strings")
        kind = part.get("type", "")
        if kind in _MEDIA:
            raise ValueError(f"MuseSparkRenderer renders text only, not {kind} content")
        if kind not in _TEXT_PARTS:
            raise ValueError(
                f"MuseSparkRenderer renders text parts only, not {kind or 'untyped'} parts"
            )
        out += _escape(str(part.get("text", "")))
    return out


def _strength(text: str) -> str:
    for effort, strength in (
        ("Reasoning effort", "Reasoning strength"),
        ("Reasoning Effort", "Reasoning Strength"),
        ("reasoning effort", "reasoning strength"),
        ("REASONING EFFORT", "REASONING STRENGTH"),
    ):
        text = text.replace(effort, strength)
    return text


def _with_arguments_decoded(message):
    """Read tool-call arguments given as a JSON string, as the template needs an object."""
    calls = message.get("tool_calls")
    if not calls:
        return message
    decoded = []
    for call in calls:
        function = call.get("function") or {}
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            arguments = json.loads(arguments) if arguments.strip() else {}
            call = {**call, "function": {**function, "arguments": arguments}}
        decoded.append(call)
    return {**message, "tool_calls": decoded}


def _json(value) -> str:
    """The template's ``tojson``."""
    return json.dumps(value, ensure_ascii=False)


def _tool_call(recipient, body, tools):
    calls = _CALLS.fullmatch(body)
    if calls is None:
        # The template writes a call's message as one block and nothing else. A second
        # block fails the invocation's checks below, while markup inside a value is kept.
        unclosed = body.lstrip().startswith(_OPEN) and _CLOSE not in body
        status = (
            ToolCallParseStatus.UNCLOSED_BLOCK
            if unclosed
            else ToolCallParseStatus.MALFORMED_STRUCTURE
        )
        return ParsedToolCall(raw=body, name=recipient, status=status)
    invoke = _INVOKE.fullmatch(calls.group(1))
    parameters = None if invoke is None else _parameters_of(invoke.group(2))
    if invoke is None or parameters is None:
        # The body is not exactly one invocation of complete, uniquely named parameters.
        return ParsedToolCall(
            raw=body, name=recipient, status=ToolCallParseStatus.MALFORMED_STRUCTURE
        )
    name = html.unescape(invoke.group(1))
    if not name:
        return ParsedToolCall(raw=body, status=ToolCallParseStatus.MISSING_NAME)
    functions = _functions(tools)
    head, dot, tail = name.partition(".")
    if dot and head == tail and head in functions and name not in functions:
        # The template's examples name calls "tool.function", so for a tool without
        # a namespace "bash.bash" can only mean bash. Nothing else is renamed, so
        # "bash.command" stays unknown.
        name = head
    schemas, root = functions.get(name, ({}, {}))
    arguments = {key: read_argument(text, schemas.get(key), root=root) for key, text in parameters}
    status = ToolCallParseStatus.OK
    if tools and name not in functions:
        # Read whole, so its message stands; the status says the tool is undeclared.
        status = ToolCallParseStatus.UNKNOWN_TOOL
    return ParsedToolCall(raw=body, name=name, arguments=arguments, status=status)


def _functions(tools):
    """Return each declared function's parameters by the name the template declares it by.

    That name is the function's own for a flat tool, and ``shell.run`` for the function
    ``run`` of the namespace ``shell``. A namespace itself is not a function, so the
    model cannot call it.
    """
    functions = {}
    for tool in tools or ():
        if tool.get("type") == "namespace":
            for name, parameters in tool_parameters(tool.get("tools")).items():
                functions[f"{tool['name']}.{name}"] = parameters
        else:
            functions.update(tool_parameters([tool]))
    return functions


def _parameters_of(text):
    """Return an invocation's parameters as ``(name, value)`` pairs.

    It returns ``None`` unless the text is nothing but complete parameters with
    distinct names.
    """
    found = []
    at = 0
    while (parameter := _PARAMETER.match(text, at)) is not None:
        found.append((html.unescape(parameter.group(1)), parameter.group(2)))
        at = parameter.end()
    if text[at:].strip() or len({key for key, _ in found}) != len(found):
        return None
    return found


def _escape(text):
    """Apply the template's ``esc``, so no control sequence or media placeholder survives."""
    for raw, safe in (
        ("<|", "< |"),
        ("<image>", "< image>"),
        ("<video>", "< video>"),
        ("<audio>", "< audio>"),
    ):
        text = text.replace(raw, safe)
    return text


def _escape_header(text):
    return _escape(text).replace("\r", " ").replace("\n", " ")


def _escape_attribute(text):
    return html.escape(_escape_header(text), quote=True).replace("&#x27;", "&#39;")
