"""The cookbook's renderers for DeepSeek-V4.1-Flash, -1017 and -1214.

Each renderer follows its checkpoint's reference format: DeepSeek-V4.1-Flash at revision
314113f8a7dadb388215396ba5fbee2c610a04d6, DeepSeek-V4.1-Flash-1017 at revision
08c8657f02291e11b6f6b63e0e16014f8e748518, and DeepSeek-V4.1-Flash-1214 at revision
1589ebaad349c28fa53ee02584ff0b48c1728522. Prime 0.2.0 has a renderer for V4 only. V4.1
renamed the tool-call tags, opens the prompt with ``<｜System｜>``, writes the reasoning
effort as a number and takes images. So this module writes the prompt text itself, and it
uses Prime only for the result types, the turn-close helper and the V4 grammar
transitions. Structural DSML tags require the ``｜DSML｜`` control token ID during parsing,
so ordinary-token spellings quoted in assistant text stay literal.

It renders what agents send, and it refuses the rest instead of copying every template
quirk. It refuses a system message after the first one, as Prime's V4.1 work does. It
takes images in user and tool messages, as the Qwen renderers do.

The template writes one ``<｜deepseek_image｜>`` per image, and the inference engine
expands it. The trainer needs the expanded form, so these renderers write the token once
for each image token. The checkpoints ship no image processor. The count comes from the
image's size, as the trainer's ``deepseek_v41_image_tokens`` computes it.

The checkpoints differ in two ways. First, V4.1 starts a turn at every user message,
tool results included, which decides whose reasoning the template drops. 1017 and 1214
start a turn only at a user message that holds text or an image. None of them drop
reasoning when the conversation declares tools. Second, 1214's authoritative
``encoding/encoding.py`` tokenizes special-token spellings in user, system and tool text
as ordinary text instead of control tokens. Only template markers, image placeholders
and the eight grounding markers in assistant text keep their control token IDs.
"""

from __future__ import annotations

import bisect
import hashlib
import io
import json
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from renderers.base import (
    MultiModalData,
    ParsedResponse,
    ParsedToolCall,
    PlaceholderRange,
    RenderedTokens,
    ToolCallParseStatus,
    extract_message_tool_names,
    trim_to_turn_close,
)
from renderers.tagged import DEEPSEEK_V4_GRAMMAR

Variant = Literal["v4.1", "1017", "1214"]

BOS, EOS = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"
SYSTEM, USER, ASSISTANT = "<｜System｜>", "<｜User｜>", "<｜Assistant｜>"
THINK_START, THINK_END = "<think>", "</think>"
IMAGE = "<｜deepseek_image｜>"
_DSML = "｜DSML｜"
_CALLS, _INVOKE, _PARAMETER = f"{_DSML} calls", f"{_DSML} invoke", f"{_DSML} parameter"

# The eight grounding markers that 1214 keeps as control tokens in assistant text.
_GROUNDING_TOKENS = (
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
)
_GROUNDING_PATTERN = re.compile("|".join(re.escape(token) for token in _GROUNDING_TOKENS))

_TOOLS_HEADER = (
    "## Tools\n\nYou have access to a set of tools to help answer the user's question. "
    f'You can invoke tools by writing a "<{_CALLS}>" block like the following:\n\n'
    f'<{_CALLS}>\n<{_INVOKE} name="$TOOL_NAME">\n'
    f'<{_PARAMETER} name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{_PARAMETER}>\n'
    f'...\n</{_INVOKE}>\n<{_INVOKE} name="$TOOL_NAME2">\n...\n</{_INVOKE}>\n</{_CALLS}>\n\n'
    'String parameters should be specified as is and set `string="true"`. For all other '
    "types (numbers, booleans, arrays, objects), pass the value in JSON format and set "
    '`string="false"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST '
    "output your complete reasoning inside <think>...</think> BEFORE any tool calls or "
    "final response.\n\nOtherwise, output directly after </think> with tool calls or "
    "final response.\n\n### Available Tool Schemas\n\n"
)
_TOOLS_FOOTER = (
    "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to "
    "invoke tool calls.\n"
)
_TOOLS_CONTROL = re.compile("|".join(re.escape(token) for token in (_DSML, THINK_START, THINK_END)))


def _split_controls(text: str, pattern: re.Pattern[str]) -> tuple[tuple[str, bool], ...]:
    parts: list[tuple[str, bool]] = []
    cursor = 0
    for match in pattern.finditer(text):
        if match.start() > cursor:
            parts.append((text[cursor : match.start()], False))
        parts.append((match.group(0), True))
        cursor = match.end()
    if cursor < len(text):
        parts.append((text[cursor:], False))
    return tuple(parts)


_TOOLS_HEADER_PARTS = _split_controls(_TOOLS_HEADER, _TOOLS_CONTROL)

# Structural DSML markers guarded on the ``｜DSML｜`` control token ID, matching
# vLLM's ``deepseek_v41`` parser. Ordinary-token spellings of these tags stay text.
_DSML_MARKERS: tuple[tuple[str, str, str], ...] = (
    ("</", " calls>", "section_end"),
    ("<", " calls>", "section_start"),
    ("</", " invoke>", "tool_end"),
    ("<", " invoke", "tool_start"),
)
_HEADER = re.compile(rf'<{re.escape(_INVOKE)} name="(.*?)">\n', re.DOTALL)
_PARAM_OPEN = re.compile(
    rf'<{re.escape(_PARAMETER)} name="(.*?)" string="(true|false)">',
    re.DOTALL,
)
_PARAM_CLOSE = f"</{_PARAMETER}>"

# The vision_config of every checkpoint. tests/contracts checks it against config.json.
PATCH_SIZE, DOWNSAMPLE_RATIO, MAX_IMAGE_TOKENS, MIN_PIXELS = 14, 3, 1024, 295936


def image_tokens(width: int, height: int) -> int:
    """Return the tokens one image spans, as the trainer's ``deepseek_v41_image_tokens`` does.

    The image is scaled up to at least ``MIN_PIXELS`` and padded to whole patches. Each
    row of merged patches ends in a newline slot, and a start and an end slot wrap the
    grid. An image over ``MAX_IMAGE_TOKENS`` shrinks, keeping its aspect, until it fits.
    """
    w: float = width
    h: float = height
    if 0 < w * h < MIN_PIXELS:
        scale = (MIN_PIXELS / (w * h)) ** 0.5
        w, h = int(w * scale), int(h * scale)
    best_h, best_w = math.ceil(h / PATCH_SIZE) * PATCH_SIZE, math.ceil(w / PATCH_SIZE) * PATCH_SIZE
    if _span(best_h, best_w) > MAX_IMAGE_TOKENS:
        best_h, best_w = _shrink_to_budget(h, w)
    return _span(best_h, best_w)


def _span(height: float, width: float) -> int:
    rows = math.ceil((height // PATCH_SIZE) / DOWNSAMPLE_RATIO)
    cols = math.ceil((width // PATCH_SIZE) / DOWNSAMPLE_RATIO)
    return rows * (cols + 1) + 2


def _shrink_to_budget(height: float, width: float) -> tuple[int, int]:
    cell = PATCH_SIZE * DOWNSAMPLE_RATIO
    aspect = height / width
    max_cols = math.sqrt((MAX_IMAGE_TOKENS - 2) / aspect + 0.25) - 0.5
    max_rows = max_cols * aspect
    if max_cols < 1.0:
        return (MAX_IMAGE_TOKENS - 2) // 2 * cell, cell
    if max_rows < 1.0:
        return cell, (MAX_IMAGE_TOKENS - 3) * cell
    scale = min(math.floor(max_cols) * cell / width, math.floor(max_rows) * cell / height)
    return (
        math.floor(height * scale / PATCH_SIZE) * PATCH_SIZE,
        math.floor(width * scale / PATCH_SIZE) * PATCH_SIZE,
    )


_BUDGETS = {"low": 50, "high": 75, "max": 100}


class DeepSeekV41RendererConfig(BaseModel):
    """The template options that ``renderer_chat_template_kwargs`` may set.

    Both templates read these names, and both give the named efforts the same budgets.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    enable_thinking: bool = True
    drop_thinking: bool = True
    reasoning_effort: Literal["low", "high", "max"] | Annotated[int, Field(ge=1, le=100)] = "high"

    @property
    def budget(self) -> int:
        effort = self.reasoning_effort
        return _BUDGETS[effort] if isinstance(effort, str) else effort


# --- messages as the template merges them ---------------------------------------------

Piece = str | Mapping[str, Any]
"""Text, or an image part, in the order the template writes them."""


@dataclass
class _Block:
    pieces: list[Piece]
    owner: int
    call_id: Any = None  # set on a tool result


@dataclass
class _Turn:
    role: str
    owner: int
    blocks: list[_Block]
    message: Mapping[str, Any]


def _text(text: Any) -> str:
    if not isinstance(text, str):
        raise TypeError("DeepSeek-V4.1 text must be a string")
    if IMAGE in text:
        raise ValueError(f"text contains {IMAGE}; pass images as image parts")
    return text


def _pieces(content: Any, *, images: bool) -> list[Piece]:
    """Return a message's text and images, joined by blank lines as the template joins them."""
    if isinstance(content, str):
        return [_text(content)]
    if not isinstance(content, list):
        raise TypeError("DeepSeek-V4.1 content must be a string or a list of parts")
    from loops_cookbook.llm.images import is_image_part

    pieces: list[Piece] = []
    for part in content:
        if pieces:
            pieces.append("\n\n")
        if isinstance(part, Mapping) and part.get("type") == "text":
            pieces.append(_text(part.get("text") or ""))
        elif images and isinstance(part, Mapping) and is_image_part(part):
            pieces.append(part)
        else:
            raise ValueError(
                "DeepSeek-V4.1 takes text parts, and images in user and tool messages only"
            )
    return pieces


_REFUSED_KEYS = ("task", "wo_eos", "response_format", "tools", "content_blocks", "thinking")


def _merge(messages: Sequence[Mapping[str, Any]]) -> list[_Turn]:
    """Merge tool results and consecutive user messages into user turns, as the template does."""
    turns: list[_Turn] = []
    for index, message in enumerate(messages):
        role = message.get("role")
        refused = [key for key in _REFUSED_KEYS if message.get(key) is not None]
        if refused:
            raise ValueError(f"the DeepSeek-V4.1 renderer does not render {refused[0]!r}")
        if role in ("user", "tool"):
            content = message.get("content")
            if role == "tool":
                if content is None:
                    raise ValueError("a DeepSeek-V4.1 tool message needs content")
                pieces = ["<tool_result>", *_pieces(content, images=True), "</tool_result>"]
                block = _Block(pieces, index, message.get("tool_call_id", ""))
            else:
                block = _Block(_pieces(content or "", images=True), index)
            if turns and turns[-1].role == "user":
                if role == "user" and content == []:
                    # The template merges a user message with no parts as no block at all.
                    continue
                turns[-1].blocks.append(block)
            else:
                turns.append(_Turn("user", index, [block], {}))
        elif role == "system" and not turns:
            turns.append(_Turn(role, index, [], message))
        elif role == "assistant":
            _text(message.get("reasoning_content") or "")  # checked even where it's dropped
            turns.append(_Turn(role, index, [], message))
        else:
            raise ValueError(
                "the DeepSeek-V4.1 renderer takes one leading system message, then user, "
                f"assistant and tool messages, not {role!r} at messages[{index}]"
            )
    return turns


def _call_ids(message: Mapping[str, Any]) -> list[Any]:
    return [
        call.get("id") or (call.get("function") or {}).get("id", "")
        for call in message.get("tool_calls") or ()
    ]


def _order(call_ids: Sequence[Any], call_id: Any) -> int:
    """Return the position of the last call with this ID, or 0, as the template sorts by."""
    position = 0
    for index, candidate in enumerate(call_ids):
        if candidate and candidate == call_id:
            position = index
    return position


def _sorted_results(items: list, call_ids: Sequence[Any], call_id) -> list:
    """Sort the tool results among ``items`` into call order, and leave the rest in place."""
    results = [item for item in items if call_id(item) is not None]
    if len(results) < 2:
        return items
    ordered = iter(sorted(results, key=lambda item: _order(call_ids, call_id(item))))
    return [next(ordered) if call_id(item) is not None else item for item in items]


def _write_tool_schemas(writer: _Writer, tools: Sequence[Mapping[str, Any]], owner: int) -> None:
    schemas = []
    for tool in tools:
        function = tool.get("function", tool)
        if tool.get("namespace") is not None or function.get("namespace") is not None:
            raise ValueError("the DeepSeek-V4.1 renderer does not render tool namespaces")
        schemas.append(json.dumps(dict(function), ensure_ascii=False))
    writer.write("\n\n", owner)
    for part, is_control in _TOOLS_HEADER_PARTS:
        if is_control:
            writer.control(part, owner)
        else:
            writer.write(part, owner)
    writer.write("\n".join(schemas) + _TOOLS_FOOTER, owner)


def _write_tool_calls(writer: _Writer, calls: Sequence[Mapping[str, Any]], owner: int) -> None:
    writer.write("\n\n<", owner, sampled=True)
    writer.control(_DSML, owner, sampled=True)
    writer.write(" calls>\n", owner, sampled=True)
    for invoke_index, call in enumerate(calls):
        if invoke_index:
            writer.write("\n", owner, sampled=True)
        function = call.get("function") or {}
        arguments = function.get("arguments")
        if not isinstance(arguments, Mapping):
            raise TypeError("DeepSeek-V4.1 tool call arguments must be an object")
        writer.write("<", owner, sampled=True)
        writer.control(_DSML, owner, sampled=True)
        writer.write(f' invoke name="{function.get("name")}">\n', owner, sampled=True)
        for param_index, (key, value) in enumerate(arguments.items()):
            if param_index:
                writer.write("\n", owner, sampled=True)
            writer.write("<", owner, sampled=True)
            writer.control(_DSML, owner, sampled=True)
            writer.write(' parameter name="', owner, sampled=True)
            writer.assistant_text(str(key), owner, sampled=True)
            is_str = isinstance(value, str)
            writer.write(f'" string="{"true" if is_str else "false"}">', owner, sampled=True)
            writer.assistant_text(
                value if is_str else json.dumps(value, ensure_ascii=False),
                owner,
                sampled=True,
            )
            writer.write("</", owner, sampled=True)
            writer.control(_DSML, owner, sampled=True)
            writer.write(" parameter>", owner, sampled=True)
        writer.write("\n</", owner, sampled=True)
        writer.control(_DSML, owner, sampled=True)
        writer.write(" invoke>", owner, sampled=True)
    writer.write("\n</", owner, sampled=True)
    writer.control(_DSML, owner, sampled=True)
    writer.write(" calls>", owner, sampled=True)


def _runs(ids: Sequence[int], token: int) -> list[PlaceholderRange]:
    runs, at = [], 0
    while at < len(ids):
        if ids[at] == token:
            start = at
            while at < len(ids) and ids[at] == token:
                at += 1
            runs.append(PlaceholderRange(offset=start, length=at - start))
        else:
            at += 1
    return runs


def _images(ids: Sequence[int], token: int, new: Sequence[Mapping[str, Any]]):
    """Report every image run, with the parts of the ``new`` images, which come last."""
    ranges = _runs(ids, token)
    if len(ranges) < len(new):
        raise ValueError(f"rendered {len(new)} images but found {len(ranges)} image runs")
    if not ranges:
        return None
    return MultiModalData(
        mm_hashes={"image": [f"deepseek-{r.offset}" for r in ranges]},
        mm_placeholders={"image": ranges},
        mm_items={"image": [{} for _ in range(len(ranges) - len(new))] + [dict(p) for p in new]},
    )


# --- the renderer ---------------------------------------------------------------------


class DeepSeekV41Renderer:
    """Renders DeepSeek-V4.1-Flash and -1017 conversations as each one's chat template does."""

    reads_calls_whole = True  # a block is read whole or reported, never in part
    is_multimodal = True  # renderers.base.is_multimodal honours this.

    def __init__(self, tokenizer, variant: Variant, config: DeepSeekV41RendererConfig):
        self._tokenizer = tokenizer
        self.variant: Variant = variant
        self.config = config
        self._eos = self._token_id(EOS)
        self._think_start = self._token_id(THINK_START)
        self._think_end = self._token_id(THINK_END)
        self._image = self._token_id(IMAGE)
        self._dsml = self._token_id(_DSML)
        self._image_cache: dict[str, int] = {}

    def _token_id(self, text: str) -> int:
        ids = self._tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{text} is not one token in this tokenizer")
        return ids[0]

    def get_stop_token_ids(self) -> list[int]:
        return [self._eos]

    def _starts_turn(self, turn: _Turn) -> bool:
        """Whether a merged user turn bounds the reasoning that the template drops."""
        if turn.role != "user":
            return False
        return self.variant == "v4.1" or any(block.call_id is None for block in turn.blocks)

    # --- rendering --------------------------------------------------------------------

    def render(self, messages, *, tools=None, add_generation_prompt=False) -> RenderedTokens:
        if not messages:
            raise ValueError("No messages provided.")
        turns = _merge(messages)
        if tools and turns[0].role != "system":
            turns.insert(0, _Turn("system", -1, [], {"content": ""}))
        call_ids: list[Any] = []
        for turn in turns:
            if turn.role == "assistant" and turn.message.get("tool_calls"):
                call_ids = _call_ids(turn.message)
            turn.blocks = _sorted_results(turn.blocks, call_ids, lambda block: block.call_id)
        thinking = self.config.enable_thinking
        drop = self.config.drop_thinking and not tools
        last_turn = max((i for i, turn in enumerate(turns) if self._starts_turn(turn)), default=-1)

        writer = _Writer()
        writer.control(BOS, -1)
        if thinking or turns[0].role == "system":
            writer.control(SYSTEM, -1)
        if thinking:
            writer.write(
                f"Reasoning Effort: {self.config.budget} (range 1-100, the higher the value, "
                "the more thorough the reasoning)\n\n",
                -1,
            )
        for index, turn in enumerate(turns):
            if turn.role == "system":
                writer.pieces(_pieces(turn.message.get("content") or "", images=False), turn.owner)
                if tools:
                    _write_tool_schemas(writer, tools, turn.owner)
            elif turn.role == "user":
                self._user(writer, turn)
            else:
                message = turn.message
                if thinking and (not drop or index > last_turn):
                    reasoning = message.get("reasoning_content") or ""
                    writer.assistant_text(reasoning, turn.owner, sampled=True)
                    writer.control(THINK_END, turn.owner, sampled=True)
                content = _pieces(message.get("content") or "", images=False)
                writer.pieces(content, turn.owner, sampled=True, assistant=True)
                if message.get("tool_calls"):
                    _write_tool_calls(writer, message["tool_calls"], turn.owner)
                writer.control(EOS, turn.owner, sampled=True)
            following = turns[index + 1].role if index + 1 < len(turns) else None
            if turn.role == "user" and (
                following == "assistant" or following is None and add_generation_prompt
            ):
                opens_reasoning = thinking and (not drop or index >= last_turn)
                writer.control(ASSISTANT, -1)
                writer.control(THINK_START if opens_reasoning else THINK_END, -1)
        return self._tokens(writer, messages)

    @staticmethod
    def _user(writer: _Writer, turn: _Turn) -> None:
        writer.control(USER, turn.owner)
        for number, block in enumerate(turn.blocks):
            if number:
                writer.write("\n\n", block.owner)
            writer.pieces(block.pieces, block.owner)

    def _tokens(self, writer: _Writer, messages, prefix: Sequence[int] = ()) -> RenderedTokens:
        """Tokenize the rendered text in one pass, as the template's text is tokenized."""
        text, images = writer.text(self._image_count)
        encoding = self._tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        owners, sampled = writer.attribute(encoding["offset_mapping"])
        ids = [*prefix, *encoding["input_ids"]]
        return RenderedTokens(
            token_ids=ids,
            message_indices=[-1] * len(prefix) + owners,
            sampled_mask=[False] * len(prefix) + sampled,
            is_content=[],
            message_roles=[message.get("role") or "" for message in messages],
            message_tool_names=extract_message_tool_names(list(messages)),
            multi_modal_data=_images(ids, self._image, images),
        )

    def _image_count(self, part: Mapping[str, Any]) -> int:
        from PIL import Image

        from loops_cookbook.llm.images import image_bytes

        raw, _ = image_bytes(part)
        key = hashlib.sha256(raw).hexdigest()
        if key not in self._image_cache:
            with Image.open(io.BytesIO(raw)) as image:
                self._image_cache[key] = image_tokens(*image.size)
        return self._image_cache[key]

    # --- continuing a sampled turn ----------------------------------------------------

    def prepare_extension(self, previous_messages, new_messages, tools):
        """Sort the new tool results into the order of the previous assistant's calls.

        The template sorts results by the calls of the latest assistant message that made
        any. The bridge sees only the new messages, so this reads those calls from the
        history. It never renders the history again.
        """
        call_ids: list[Any] = []
        for message in previous_messages:
            if message.get("role") == "assistant" and message.get("tool_calls"):
                call_ids = _call_ids(message)
        return _sorted_results(
            list(new_messages),
            call_ids,
            lambda m: m.get("tool_call_id", "") if m.get("role") == "tool" else None,
        )

    def bridge_to_next_turn(
        self,
        previous_prompt_ids,
        previous_completion_ids,
        new_messages,
        *,
        tools=None,
        previous_multi_modal_data=None,
    ) -> RenderedTokens | None:
        """Extend the sampled tokens with the new messages, or return ``None`` to render in full.

        The new messages must be user and tool messages. The bridge declines when a full
        render would drop the sampled reasoning, which happens in thinking mode with
        ``drop_thinking`` on, no tools, and a new message that starts a turn.
        """
        if not previous_prompt_ids or not new_messages:
            return None
        if any(message.get("role") not in ("user", "tool") for message in new_messages):
            return None
        try:
            (turn,) = _merge(new_messages)
        except (ValueError, TypeError):
            return None
        config = self.config
        if (
            config.enable_thinking
            and config.drop_thinking
            and not tools
            and self._starts_turn(turn)
        ):
            return None
        completion = list(previous_completion_ids)
        parsed = self.parse_response(completion, prompt_ids=list(previous_prompt_ids), tools=tools)
        if parsed.reasoning_complete is False:
            if self._eos in completion:
                return None
            completion.append(self._think_end)
        prefix = trim_to_turn_close(
            list(previous_prompt_ids), completion, {self._eos}, synthesize_close=self._eos
        )
        if prefix is None:
            return None
        writer = _Writer()
        self._user(writer, turn)
        # A continuation always ends at or after the last turn, so reasoning opens.
        writer.control(ASSISTANT, -1)
        writer.control(THINK_START if config.enable_thinking else THINK_END, -1)
        try:
            return self._tokens(writer, new_messages, prefix)
        except (ValueError, TypeError):
            return None

    # --- parsing ----------------------------------------------------------------------

    def parse_response(self, token_ids, *, tools=None, prompt_ids=None) -> ParsedResponse:
        """Read a completion, and read each tool argument back as the template wrote it.

        Structural DSML tags require the ``｜DSML｜`` control token ID, so ordinary-token
        spellings quoted in assistant text stay literal. The template marks each argument
        with ``string="true"`` or ``string="false"``. A string comes back exactly as
        written. Any other value comes back as its JSON, or as the text when it isn't
        JSON, for the tool to judge.
        """
        ids = list(token_ids)
        if self._eos in ids:
            ids = ids[: ids.index(self._eos)]
        thinking = (
            prompt_ids[-1] == self._think_start if prompt_ids else self.config.enable_thinking
        )
        reasoning_open, reasoning, content, tools_blocks = _scan_dsml_response(
            self._tokenizer,
            ids,
            thinking=thinking,
            think_start_id=self._think_start,
            think_end_id=self._think_end,
            dsml_id=self._dsml,
        )
        if tools_blocks and content.endswith("\n\n"):
            # The template writes a blank line between the content and the calls.
            content = content[:-2]
        declared = {tool.get("function", tool).get("name") for tool in tools or ()}
        return ParsedResponse(
            content=content,
            reasoning_content=reasoning,
            tool_calls=[_read_call(block, declared) for block in tools_blocks],
            reasoning_complete=not reasoning_open,
        )


@dataclass(frozen=True)
class _Lexeme:
    terminal: str
    text: str
    start: int
    end: int
    dsml_offset: int | None = None


@dataclass(frozen=True)
class _ToolBlock:
    text: str
    token_span: tuple[int, int]
    closed: bool
    dsml_offsets: frozenset[int]


def _decode(tokenizer, ids: Sequence[int]) -> str:
    return tokenizer.decode(ids, skip_special_tokens=False) if ids else ""


def _token_start(tokenizer, slice_ids: Sequence[int], base: int, suffix: str) -> int:
    """Return the first token index in ``slice_ids`` that completes ``suffix``."""
    for pos in range(len(slice_ids) - 1, -1, -1):
        if _decode(tokenizer, slice_ids[pos:]).endswith(suffix):
            return base + pos
    return base


def _token_end(tokenizer, slice_ids: Sequence[int], base: int, prefix: str) -> int:
    """Return the exclusive token index in ``slice_ids`` that covers ``prefix``."""
    for pos in range(1, len(slice_ids) + 1):
        if _decode(tokenizer, slice_ids[:pos]).startswith(prefix):
            return base + pos
    return base + len(slice_ids)


def _lex_dsml_run(
    tokenizer,
    ids: Sequence[int],
    run_start: int,
    run_end: int,
    dsml_id: int,
) -> Iterator[_Lexeme]:
    """Emit DSML terminals only where ``dsml_id`` produced the inner ``｜DSML｜`` token."""
    positions = [i for i in range(run_start, run_end) if ids[i] == dsml_id]
    if not positions:
        if run_start < run_end:
            yield _Lexeme("text", _decode(tokenizer, ids[run_start:run_end]), run_start, run_end)
        return

    bounds = [run_start, *(pos + 1 for pos in positions)]
    ends = [*positions, run_end]
    slices = [ids[start:end] for start, end in zip(bounds, ends)]
    texts = [_decode(tokenizer, chunk) for chunk in slices]

    consumed_left = 0
    for j, pos in enumerate(positions):
        rem = texts[j][consumed_left:]
        right = texts[j + 1]
        matched: tuple[str, str, str] | None = None
        for before, after, terminal in _DSML_MARKERS:
            if rem.endswith(before) and right.startswith(after):
                matched = (before, after, terminal)
                break
        if matched is None:
            if rem:
                yield _Lexeme("text", rem, bounds[j], pos)
            yield _Lexeme("text", _DSML, pos, pos + 1, dsml_offset=0)
            consumed_left = 0
            continue
        before, after, terminal = matched
        lead = rem[: len(rem) - len(before)]
        marker_start = _token_start(tokenizer, slices[j], bounds[j], before)
        marker_end = _token_end(tokenizer, slices[j + 1], bounds[j + 1], after)
        if lead:
            yield _Lexeme("text", lead, bounds[j], marker_start)
        yield _Lexeme(
            terminal,
            f"{before}{_DSML}{after}",
            marker_start,
            marker_end,
            dsml_offset=len(before),
        )
        consumed_left = len(after)

    tail = texts[-1][consumed_left:]
    if tail:
        yield _Lexeme("text", tail, bounds[-1], run_end)


def _lex_response(
    tokenizer,
    ids: Sequence[int],
    think_start_id: int,
    think_end_id: int,
    dsml_id: int,
) -> Iterator[_Lexeme]:
    atomic = {think_start_id: "think_start", think_end_id: "think_end"}
    start = 0
    for index, token_id in enumerate(ids):
        terminal = atomic.get(token_id)
        if terminal is None:
            continue
        yield from _lex_dsml_run(tokenizer, ids, start, index, dsml_id)
        yield _Lexeme(terminal, _decode(tokenizer, [token_id]), index, index + 1)
        start = index + 1
    yield from _lex_dsml_run(tokenizer, ids, start, len(ids), dsml_id)


def _scan_dsml_response(
    tokenizer,
    ids: list[int],
    *,
    thinking: bool,
    think_start_id: int,
    think_end_id: int,
    dsml_id: int,
) -> tuple[bool, str | None, str, list[_ToolBlock]]:
    """Run DeepSeek-V4's channel grammar while guarding DSML tags on ``dsml_id``."""
    state = "reasoning" if thinking else "content"
    opened = thinking
    reasoning: list[str] = []
    content: list[str] = []
    tools: list[_ToolBlock] = []
    tool_text: list[str] = []
    tool_dsml: set[int] = set()
    tool_len = 0
    tool_start = 0

    def append_tool(lexeme: _Lexeme) -> None:
        nonlocal tool_len
        if lexeme.dsml_offset is not None:
            tool_dsml.add(tool_len + lexeme.dsml_offset)
        tool_text.append(lexeme.text)
        tool_len += len(lexeme.text)

    for lexeme in _lex_response(tokenizer, ids, think_start_id, think_end_id, dsml_id):
        next_state = DEEPSEEK_V4_GRAMMAR.transitions.get((state, lexeme.terminal))
        if next_state is None:
            if state == "tool":
                append_tool(lexeme)
            elif state == "reasoning":
                reasoning.append(lexeme.text)
            elif state == "content":
                content.append(lexeme.text)
            continue
        if state == "tool" and next_state != "tool":
            closed = lexeme.terminal == "tool_end"
            if closed:
                append_tool(lexeme)
            tools.append(
                _ToolBlock(
                    "".join(tool_text),
                    (tool_start, lexeme.end if closed else lexeme.start),
                    closed,
                    frozenset(tool_dsml),
                )
            )
        elif state != "tool" and next_state == "tool":
            tool_start = lexeme.start
            tool_text = []
            tool_dsml = set()
            tool_len = 0
            append_tool(lexeme)
        state = next_state
        opened |= state == "reasoning"
    if state == "tool":
        tools.append(
            _ToolBlock(
                "".join(tool_text),
                (tool_start, len(ids)),
                False,
                frozenset(tool_dsml),
            )
        )
    return (
        state == "reasoning",
        "".join(reasoning) if opened else None,
        "".join(content),
        tools,
    )


def _read_call(block: _ToolBlock, declared: set[Any]) -> ParsedToolCall:
    """Read one ``invoke`` block whole, or report why it can't be read."""
    raw = block.text
    header = _HEADER.match(raw)
    name = header.group(1) if header else None
    end = f"</{_INVOKE}>"
    body_start = header.end() if header else 0
    body_end = len(raw) - len(end) if block.closed else len(raw)
    body = raw[body_start:body_end] if header else ""
    body_dsml = sorted(
        offset - body_start for offset in block.dsml_offsets if body_start <= offset < body_end
    )
    arguments: dict[str, Any] = {}
    # A quote in a name, or a control tag opener in a value, means that a match ran past
    # an unclosed or misspelled tag into the next one, so the call can't be read whole.
    malformed = header is None or '"' in (name or "")
    rest, cursor = [], 0
    index = 0
    while index < len(body_dsml):
        pos = body_dsml[index]
        open_start = pos - 1
        if open_start < cursor or body[open_start:pos] != "<":
            index += 1
            continue
        opened = _PARAM_OPEN.match(body, open_start)
        if opened is None:
            index += 1
            continue
        open_end = opened.end()
        close_index = index + 1
        while close_index < len(body_dsml):
            close_pos = body_dsml[close_index]
            if close_pos - 2 >= open_end and body.startswith(_PARAM_CLOSE, close_pos - 2):
                break
            close_index += 1
        if close_index >= len(body_dsml):
            break
        close_start = body_dsml[close_index] - 2
        close_end = close_start + len(_PARAM_CLOSE)
        rest.append(body[cursor:open_start])
        cursor = close_end
        key, is_string = opened.groups()
        value = body[open_end:close_start]
        inner_opener = any(body[p - 1 : p] == "<" for p in body_dsml[index + 1 : close_index])
        if not key or '"' in key or key in arguments or inner_opener:
            malformed = True
        elif is_string == "true":
            arguments[key] = value
        else:
            try:
                arguments[key] = json.loads(value)
            except json.JSONDecodeError:
                arguments[key] = value
        index = close_index + 1
    rest.append(body[cursor:])
    # The template writes the parameters one per line, so only newlines may remain.
    if "".join(rest).strip("\n"):
        malformed = True
    if not block.closed:
        status = ToolCallParseStatus.UNCLOSED_BLOCK
    elif not name:
        status = ToolCallParseStatus.MISSING_NAME
    elif malformed:
        status = ToolCallParseStatus.MALFORMED_STRUCTURE
    elif declared and name not in declared:
        status = ToolCallParseStatus.UNKNOWN_TOOL
    else:
        status = ToolCallParseStatus.OK
    return ParsedToolCall(
        raw=raw, name=name, arguments=arguments, token_span=block.token_span, status=status
    )


class DeepSeekV41Renderer1214(DeepSeekV41Renderer):
    """Renders DeepSeek-V4.1-Flash-1214 as ``encoding/encoding.py``'s ``tokenize_prompt`` does.

    Template markers, expanded image tokens and the eight grounding markers in assistant
    text keep their control token IDs. Any special-token spelling elsewhere, such as in
    user text or tool results, tokenizes as ordinary text through a copy of the fast
    tokenizer backend with ``added_tokens`` removed.
    """

    def __init__(self, tokenizer, config: DeepSeekV41RendererConfig):
        super().__init__(tokenizer, "1214", config)
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None:
            raise TypeError("DeepSeek-V4.1-Flash-1214 requires a Hugging Face fast tokenizer")
        data = json.loads(backend.to_str())
        self._special_ids: dict[str, int] = {
            token["content"]: token["id"] for token in data["added_tokens"]
        }
        # Clear batch settings on the private copy so literal encodes stay stateless and
        # safe to share across RenderPool threads without touching the caller's backend.
        data["added_tokens"] = []
        data["padding"] = None
        data["truncation"] = None
        self._plain = type(backend).from_str(json.dumps(data, ensure_ascii=False))

    def _tokens(self, writer: _Writer, messages, prefix: Sequence[int] = ()) -> RenderedTokens:
        """Tokenize literal slices with ``added_tokens`` off and emit control tokens by ID."""
        text, images, specials = writer.text_with_specials(self._image_count)
        ids: list[int] = list(prefix)
        offsets: list[tuple[int, int]] = []
        cursor = 0
        for start, end in specials:
            if start > cursor:
                encoded = self._plain.encode(text[cursor:start], add_special_tokens=False)
                ids.extend(encoded.ids)
                offsets.extend((cursor + s, cursor + e) for s, e in encoded.offsets)
            token = text[start:end]
            token_id = self._special_ids.get(token)
            if token_id is None:
                raise ValueError(f"tokenizer does not define control token {token!r}")
            ids.append(token_id)
            offsets.append((start, end))
            cursor = end
        if cursor < len(text):
            encoded = self._plain.encode(text[cursor:], add_special_tokens=False)
            ids.extend(encoded.ids)
            offsets.extend((cursor + s, cursor + e) for s, e in encoded.offsets)
        owners, sampled = writer.attribute(offsets)
        return RenderedTokens(
            token_ids=ids,
            message_indices=[-1] * len(prefix) + owners,
            sampled_mask=[False] * len(prefix) + sampled,
            is_content=[],
            message_roles=[message.get("role") or "" for message in messages],
            message_tool_names=extract_message_tool_names(list(messages)),
            multi_modal_data=_images(ids, self._image, images),
        )


class _Writer:
    """Collects the rendered text with each character's owner, generated flag and control spans."""

    def __init__(self) -> None:
        self._spans: list[tuple[Piece, int, bool, Literal["text", "control", "assistant"]]] = []
        self._starts: list[int] = []
        self._owners: list[tuple[int, bool]] = []

    def write(self, text: str, owner: int, *, sampled: bool = False) -> None:
        if text:
            self._spans.append((text, owner, sampled, "text"))

    def control(self, token: str, owner: int, *, sampled: bool = False) -> None:
        if token:
            self._spans.append((token, owner, sampled, "control"))

    def assistant_text(self, text: str, owner: int, *, sampled: bool = False) -> None:
        if text:
            self._spans.append((text, owner, sampled, "assistant"))

    def pieces(
        self,
        pieces: Sequence[Piece],
        owner: int,
        *,
        sampled: bool = False,
        assistant: bool = False,
    ) -> None:
        kind: Literal["text", "assistant"] = "assistant" if assistant else "text"
        for piece in pieces:
            if not isinstance(piece, str) or piece:
                self._spans.append((piece, owner, sampled, kind))

    def text(self, count) -> tuple[str, list[Mapping[str, Any]]]:
        """Return the text, with each image expanded to its tokens, and the images in order."""
        text, images, _ = self._build(count, collect_specials=False)
        return text, images

    def text_with_specials(
        self, count
    ) -> tuple[str, list[Mapping[str, Any]], list[tuple[int, int]]]:
        """Return the text, the images in order, and the character spans of control tokens."""
        return self._build(count, collect_specials=True)

    def _build(
        self, count, *, collect_specials: bool
    ) -> tuple[str, list[Mapping[str, Any]], list[tuple[int, int]]]:
        parts: list[str] = []
        images: list[Mapping[str, Any]] = []
        specials: list[tuple[int, int]] = []
        position = 0
        image_len = len(IMAGE)
        for piece, owner, sampled, kind in self._spans:
            if not isinstance(piece, str):
                images.append(piece)
                n = count(piece)
                piece_text = IMAGE * n
                if collect_specials:
                    for i in range(n):
                        start = position + i * image_len
                        specials.append((start, start + image_len))
            else:
                piece_text = piece
                if collect_specials:
                    if kind == "control":
                        specials.append((position, position + len(piece_text)))
                    elif kind == "assistant":
                        for match in _GROUNDING_PATTERN.finditer(piece_text):
                            specials.append((position + match.start(), position + match.end()))
            parts.append(piece_text)
            self._starts.append(position)
            self._owners.append((owner, sampled))
            position += len(piece_text)
        return "".join(parts), images, specials

    def attribute(self, offsets) -> tuple[list[int], list[bool]]:
        """Give each token the owner and flag of the text where it starts."""
        owners, sampled = [], []
        for start, _ in offsets:
            owner, flag = self._owners[max(bisect.bisect_right(self._starts, start) - 1, 0)]
            owners.append(owner)
            sampled.append(flag)
        return owners, sampled


def v41(tokenizer, chat_template_kwargs):
    """Build the renderer for DeepSeek-V4.1-Flash, which the cookbook selects for it."""
    return _wrap(tokenizer, "v4.1", chat_template_kwargs)


def v41_1017(tokenizer, chat_template_kwargs):
    """Build the renderer for DeepSeek-V4.1-Flash-1017, which the cookbook selects for it."""
    return _wrap(tokenizer, "1017", chat_template_kwargs)


def v41_1214(tokenizer, chat_template_kwargs):
    """Build the renderer for DeepSeek-V4.1-Flash-1214, which the cookbook selects for it."""
    return _wrap(tokenizer, "1214", chat_template_kwargs)


def _wrap(tokenizer, variant: Variant, chat_template_kwargs):
    from loops_cookbook.llm.prime import PrimeRenderer

    config = DeepSeekV41RendererConfig(**dict(chat_template_kwargs))
    built = (
        DeepSeekV41Renderer1214(tokenizer, config)
        if variant == "1214"
        else DeepSeekV41Renderer(tokenizer, variant, config)
    )
    return PrimeRenderer(built, prepare_extension=built.prepare_extension)
