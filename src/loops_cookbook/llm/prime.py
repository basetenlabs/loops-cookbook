"""An adapter that makes Prime Intellect's renderers meet the cookbook's ``Renderer`` contract."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Any

import renderers
from baseten.loops.models import EncodedTextChunk, ModelInput
from jinja2 import TemplateError
from renderers.inkling import InklingRenderer
from renderers.inkling2 import Inkling2Renderer

from loops_cookbook.evidence import token_array
from loops_cookbook.llm.images import (
    image_bytes,
    image_parts,
    image_placeholders,
    is_image_part,
    is_video_part,
    model_input_from_placeholders,
)
from loops_cookbook.llm.rendering import (
    Message,
    ParsedReply,
    RenderedConversation,
    RenderedPrompt,
    RenderingError,
    Tool,
    UnsupportedContextError,
    renders_back,
    token_ids,
)
from loops_cookbook.llm.structure import plain_copy

# Only these multimodal renderers leave the loop without images, because
# tests/contracts/test_render_pool.py checks that their text path keeps no state.
POOLED_WITHOUT_IMAGES = frozenset(
    {
        "renderers.gemma4.Gemma4Renderer",
        "renderers.qwen35.Qwen35Renderer",
        "renderers.qwen3_vl.Qwen3VLRenderer",
        "loops_cookbook.llm.renderer_extensions.deepseek_v41.DeepSeekV41Renderer",
        "loops_cookbook.llm.renderer_extensions.deepseek_v41.DeepSeekV41Renderer1214",
        "loops_cookbook.llm.renderer_extensions.glm53.GLM53Renderer",
        "loops_cookbook.llm.renderer_extensions.nemotron.SuperVLRenderer",
        # This one renders and bridges exactly as Prime's Qwen35Renderer does.
        "loops_cookbook.llm.renderer_extensions.qwen35.Qwen35CompatibilityRenderer",
        "loops_cookbook.llm.renderer_extensions.qwen36.Qwen36ArgumentsRenderer",
        "loops_cookbook.llm.renderer_extensions.qwen36.Qwen38ArgumentsRenderer",
        "loops_cookbook.llm.renderer_extensions.qwen4.Qwen4ArgumentsRenderer",
    }
)


# These Prime renderers encode some text with split_special_tokens on and some with it
# off. transformers keeps that setting on the tokenizer they share, so an encode on one
# thread can run under another thread's setting and split a control token. A
# RenderPool leaves them on the loop, with images or without.
SPLITS_SPECIAL_TOKENS_PER_CALL = (InklingRenderer, Inkling2Renderer)


class PrimeRenderer:
    """Wraps a Prime renderer so the cookbook's model client can render and parse with it."""

    def __init__(self, renderer, *, prepare_extension=None):
        self._renderer = renderer
        self._prepare_extension = prepare_extension

    @property
    def stop_sequences(self) -> tuple[int, ...]:
        """The token IDs that end the model's turn, as the Prime renderer gives them."""
        return tuple(self._renderer.get_stop_token_ids())

    @property
    def thread_safe(self) -> bool:
        """Return whether several threads may render and bridge through this renderer at once.

        Prime's text renderers keep nothing between calls. Their tokenizer's encode is
        safe to share while nothing changes its truncation, padding or
        ``split_special_tokens`` settings. The renderers in
        ``SPLITS_SPECIAL_TOKENS_PER_CALL`` change ``split_special_tokens`` from one
        encode to the next, so a ``RenderPool`` leaves them on the loop. Prime's
        multimodal renderers cache images and load their processor on first use, without
        a lock, so a ``RenderPool`` leaves them on the loop too.
        """
        if isinstance(self._renderer, SPLITS_SPECIAL_TOKENS_PER_CALL):
            return False
        return not renderers.base.is_multimodal(self._renderer)

    @property
    def supports_structured_outputs(self) -> bool:
        """Return whether the sampler enforces structured outputs on this model's answers.

        It is true unless the Prime renderer sets ``supports_structured_outputs = False``.
        """
        return getattr(self._renderer, "supports_structured_outputs", True) is not False

    @property
    def copies_inputs(self) -> bool:
        """Return whether this renderer copies the messages and tools it is given.

        It copies them before Prime sees them and only reads the previous messages of a
        bridge. So it never changes a caller's objects, and a caller need not copy them
        for it.
        """
        return True

    @property
    def thread_safe_without_images(self) -> bool:
        """Return whether several threads may render and bridge at once when no call has an image.

        It is true only for the multimodal renderer classes in
        ``POOLED_WITHOUT_IMAGES``. Each of them loads its processor and fills its image
        cache only while it processes an image part, so without images it keeps nothing
        between calls. Any other class stays on the loop, including a subclass of a
        listed one.
        """
        renderer_class = type(self._renderer)
        return f"{renderer_class.__module__}.{renderer_class.__qualname__}" in POOLED_WITHOUT_IMAGES

    @property
    def supports_images(self) -> bool:
        """Return whether the renderer is multimodal with one placeholder per image token.

        Kimi K2.5 renders one ``<|media_pad|>`` per image and lets the engine expand
        it. So its rendered length is not the trainer's ``expected_tokens``, and it
        needs a translation that the cookbook does not implement.
        """
        return renderers.base.is_multimodal(self._renderer) and not _is_kimi(self._renderer)

    def render(self, messages: Sequence[Message], tools: Sequence[Tool] = ()) -> RenderedPrompt:
        """Render ``messages`` and ``tools`` into a prompt that ends where the model's turn starts.

        Messages or images the renderer cannot represent are refused before rendering.
        """
        checked = check_messages(messages, tool_output_images=self._renders_tool_output_images)
        self._require_image_support(checked)
        rendered = _call(
            self._renderer.render,
            checked,
            tools=self._check_tools(tools),
            add_generation_prompt=True,
        )
        ids = token_ids(rendered.token_ids)
        order = renderers.base.render_order(self._renderer, list(checked))
        images = [image_bytes(part) for part in _rendered_image_parts(rendered, checked, order)]
        return RenderedPrompt(
            ids, model_input_from_placeholders(ids, _placeholders(rendered), images)
        )

    def render_conversation(
        self, messages: Sequence[Message], tools: Sequence[Tool] = ()
    ) -> RenderedConversation:
        """Render ``messages`` as history, with each token's owner and generated flag."""
        checked = check_messages(messages, tool_output_images=self._renders_tool_output_images)
        self._require_image_support(checked)
        rendered = _call(
            self._renderer.render,
            checked,
            tools=self._check_tools(tools),
            add_generation_prompt=False,
        )
        ids = token_ids(rendered.token_ids)
        if len(rendered.sampled_mask) != len(ids):
            raise RenderingError(
                f"{type(self._renderer).__name__} does not report which tokens the model "
                "generates, which supervised training needs"
            )
        order = renderers.base.render_order(self._renderer, list(checked))
        images = [image_bytes(part) for part in _rendered_image_parts(rendered, checked, order)]
        return RenderedConversation(
            ids,
            model_input_from_placeholders(ids, _placeholders(rendered), images),
            tuple(rendered.message_indices),
            tuple(bool(flag) for flag in rendered.sampled_mask),
        )

    # ``tokenize`` and ``detokenize`` read Prime's private ``_tokenizer``, which every
    # Prime renderer holds. The Prime pin in pyproject.toml keeps it there.
    def tokenize(self, text: str) -> tuple[int, ...]:
        """Return ``text`` as the model's tokenizer encodes it, special tokens included."""
        return tuple(token_ids(self._renderer._tokenizer.encode(text, add_special_tokens=False)))

    def detokenize(self, ids: Sequence[int]) -> str:
        """Return the exact text of ``ids``, special tokens included."""
        return self._renderer._tokenizer.decode(list(ids), skip_special_tokens=False)

    # Prime's thinking renderers keep their ``</think>`` token ID in a private
    # ``_think_end``, as they keep ``_tokenizer``. The same pin keeps it there.
    def reasoning_tokens(self, completion_ids: Sequence[int], parsed: ParsedReply) -> int | None:
        """Count the completion's tokens before its reasoning closed.

        The count is all of them when the reasoning never closed, and 0 without
        reasoning. A cookbook renderer that counts its own, because its reasoning does
        not close on one token, is asked. Otherwise it is ``None`` when this renderer
        has no single-token ``</think>`` to find.
        """
        own = getattr(self._renderer, "reasoning_tokens", None)
        if callable(own):
            return own(list(completion_ids), parsed)
        end = getattr(self._renderer, "_think_end", None)
        if not isinstance(end, int):
            return None
        # The parser says whether there was reasoning, and the marker only says where it
        # ended. A ``</think>`` written with reasoning off belongs to the answer. Parsers
        # report reasoning of whitespace alone as none, so it counts 0. Telling it apart
        # from a ``</think>`` in an answer needs the prompt, which is too much work for
        # a usage count.
        if parsed.reasoning_complete is False:
            return len(completion_ids)
        if parsed.reasoning_content is None:
            return 0
        return completion_ids.index(end) if end in completion_ids else None

    def bridge(
        self,
        prompt_ids: Sequence[int],
        completion_ids: Sequence[int],
        new_messages: Sequence[Message],
        tools: Sequence[Tool] = (),
        *,
        previous_messages: Sequence[Message] = (),
        previous_prompt_input: ModelInput | None = None,
    ) -> RenderedPrompt | None:
        """Extend the sampled prefix with the new messages, instead of rendering in full.

        This is an optional fast path. The caller must confirm that the earlier history
        and the tools are unchanged. An image-capable renderer requires
        ``previous_prompt_input``. Without the previous prompt's chunk structure, earlier
        images can't be carried into the new prompt. So the bridge declines, and the
        caller renders in full.
        """
        prior = len(prompt_ids) + len(completion_ids)
        messages = check_messages(new_messages, tool_output_images=self._renders_tool_output_images)
        self._require_image_support(messages)
        declarations = self._check_tools(tools)
        if self._prepare_extension is not None:
            messages = self._prepare_extension(previous_messages, messages, declarations)
        options: dict[str, Any] = {}
        previous_count = 0
        if self.supports_images:
            if previous_prompt_input is None:
                return None
            previous_count = len(image_placeholders(previous_prompt_input))
            # Prime reads any prior data as earlier images, even with no images in it,
            # and its Nemotron 3.5 renderer then declines every bridge.
            if previous_count:
                options["previous_multi_modal_data"] = _slim_multimodal(previous_prompt_input)
        call_ids = None
        if getattr(self._renderer, "supports_previous_tool_call_ids", False):
            call_ids = _previous_tool_call_ids(previous_messages)
            if call_ids is not None:
                options["previous_tool_call_ids"] = call_ids
        previous_input = previous_prompt_input or ModelInput.from_ints(token_array(prompt_ids))
        # Prime takes lists, so this call is the one place the bridge expands the prefix.
        result = _call(
            self._renderer.bridge_to_next_turn,
            list(prompt_ids),
            list(completion_ids),
            messages,
            tools=declarations,
            **options,
        )
        if result is None:
            return None
        ids = token_ids(result.token_ids)
        if not ids.startswith(prompt_ids, completion_ids):
            return None
        # Prime merges prior images ahead of the new turn's, so only the tail is new here.
        tail = [
            (offset - prior, length) for offset, length in _placeholders(result)[previous_count:]
        ]
        order = _bridged_order(self._renderer, messages, call_ids)
        images = [image_bytes(part) for part in _rendered_image_parts(result, messages, order)]
        prefix = previous_input.append(EncodedTextChunk(tokens=token_array(completion_ids)))
        extension = model_input_from_placeholders(ids[prior:], tail, images)
        return RenderedPrompt(ids, ModelInput(chunks=[*prefix.chunks, *extension.chunks]))

    @property
    def _renders_tool_output_images(self) -> bool:
        """Return whether the renderer renders images inside bundled tool ``output`` entries.

        GLM's template renders them, and the cookbook's GLM extension flattens them.
        Prime's own renderers would drop them.
        """
        return bool(getattr(self._renderer, "renders_tool_output_images", False))

    def _check_tools(self, tools: Sequence[Tool]) -> list[dict]:
        """Validate the tools, with namespaces only for a renderer that renders them.

        A renderer declares ``renders_tool_namespaces`` when its template declares a
        namespace's functions. Muse Spark Open's template does.
        """
        return check_tools(
            tools, namespaces=bool(getattr(self._renderer, "renders_tool_namespaces", False))
        )

    def _require_image_support(self, messages: Sequence[Message]) -> None:
        if image_parts(messages) and not self.supports_images:
            raise UnsupportedContextError(
                f"{type(self._renderer).__name__} does not support image inputs in this cookbook"
            )

    def parse(
        self,
        prompt_ids: Sequence[int],
        completion_ids: Sequence[int],
        tools: Sequence[Tool] = (),
    ) -> ParsedReply:
        """Read the reply from ``completion_ids``.

        The native message is ``None`` when any tool call did not parse, so the caller
        chooses the history to append.
        """
        parsed = self._renderer.parse_response(
            list(token_ids(completion_ids)),
            prompt_ids=list(token_ids(prompt_ids)),
            tools=self._check_tools(tools),
        )
        calls = tuple(parsed.tool_calls)
        native: dict[str, Any] = {"role": "assistant", "content": parsed.content}
        if parsed.reasoning_content is not None:
            native["reasoning_content"] = parsed.reasoning_content
        if parsed.tool_calls:
            native["tool_calls"] = [
                {
                    "type": "function",
                    **({"id": call.id} if call.id is not None else {}),
                    "function": {"name": call.name, "arguments": deepcopy(call.arguments)},
                }
                for call in parsed.tool_calls
                if call.name is not None
            ]
        # Prime returns every call it attempted. Only a renderer that reads a block whole
        # can vouch for a call it marked unknown_tool or invalid_json; Prime's own parsers
        # may have dropped part of such a block, so for them only an ok call keeps the
        # message. Without one, the caller continues from the sampled tokens.
        whole = bool(getattr(self._renderer, "reads_calls_whole", False))
        if not all(renders_back(call) and (whole or call.status == "ok") for call in calls):
            native = None
        return ParsedReply(
            parsed.content, parsed.reasoning_content, calls, parsed.reasoning_complete, native
        )


# --- message and tool validation ------------------------------------------------------


def check_messages(messages: Sequence[Message], *, tool_output_images: bool = False) -> list[dict]:
    """Copy the history and reject content the renderer would drop or cannot represent.

    ``tool_output_images`` allows image parts inside a tool message's bundled
    ``output`` entries, for renderers that render them.

    An image in an assistant message is refused. A model writes text, so such an image
    is a mistake in the history, and some templates would write it among the tokens
    that train as sampled.
    """
    result = deepcopy([dict(message) for message in messages])
    for message in result:
        content = message.get("content")
        if (
            message.get("role") == "assistant"
            and isinstance(content, list)
            and any(isinstance(part, dict) and is_image_part(part) for part in content)
        ):
            raise UnsupportedContextError(
                "an assistant message holds an image. A model writes text, so put images "
                "in user and tool messages."
            )
        _check_content(
            message.get("content"),
            tool=message.get("role") == "tool",
            tool_output_images=tool_output_images,
        )
    return result


def _check_content(content: Any, *, tool: bool = False, tool_output_images: bool = False) -> None:
    if content is None or isinstance(content, str):
        return
    if isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                continue
            if isinstance(part, dict):
                if part.get("type") == "text" and isinstance(part.get("text"), str):
                    continue
                if is_image_part(part):
                    continue
                if (
                    tool
                    and part.get("type") == "tool_reference"
                    and isinstance(part.get("name"), str)
                ):
                    continue
                if tool and "output" in part:
                    output = part["output"]
                    if (
                        not tool_output_images
                        and isinstance(output, list)
                        and any(is_image_part(item) for item in output)
                    ):
                        raise UnsupportedContextError(
                            "images inside a tool part's output are not rendered. "
                            "Put them directly in the tool message's content list."
                        )
                    _check_content(output, tool=tool, tool_output_images=tool_output_images)
                    continue
                if part.get("type") == "thinking":
                    raise UnsupportedContextError(
                        "Prime history uses reasoning_content, not thinking content parts"
                    )
                if is_video_part(part) or part.get("type") in {"audio", "audio_url", "input_audio"}:
                    raise UnsupportedContextError("Only text and image content parts are supported")
            raise UnsupportedContextError("Only text and image content parts are supported")
        return
    raise RenderingError("Message content must use the selected renderer's text message format")


def check_tools(tools: Sequence[Tool], *, namespaces: bool = False) -> list[dict]:
    """Copy the tools and reject any the renderer cannot declare.

    With ``namespaces``, a tool may also be a namespace, written as
    ``{"type": "namespace", "name": ..., "tools": [...]}``. Each tool inside it must be a
    named function tool. The model calls a namespace's member ``run`` of ``shell`` as
    ``shell.run``, so each name the model calls, and each namespace's name, must be
    declared once. Otherwise the parser could not tell which declaration a call means.
    """
    result = []
    spaces: set[str] = set()
    called: set[str] = set()
    for tool in tools:
        value = plain_copy(dict(tool))
        if value.get("type") == "namespace":
            if not namespaces:
                raise UnsupportedContextError("This renderer does not declare tool namespaces")
            _check_namespace(value)
            if value["name"] in spaces:
                raise RenderingError(f"Tool namespace {value['name']!r} is declared twice")
            spaces.add(value["name"])
            names = [f"{value['name']}.{_function_name(m)}" for m in value["tools"]]
        else:
            _check_function(value)
            names = [_function_name(value)]
        if namespaces:
            for name in names:
                if name in called:
                    raise RenderingError(f"Tools declare the callable name {name!r} twice")
                called.add(name)
        result.append(value)
    return result


def _function_name(tool: dict) -> str:
    return tool.get("function", tool)["name"]


def _check_function(tool: dict) -> None:
    if "function" in tool and tool.get("type", "function") != "function":
        raise UnsupportedContextError("Only function tool schemas are supported")
    declaration = tool.get("function", tool)
    if not isinstance(declaration, dict) or not isinstance(declaration.get("name"), str):
        raise RenderingError("Tool schemas require a function name")


def _check_namespace(namespace: dict) -> None:
    if not isinstance(namespace.get("name"), str) or not namespace["name"]:
        raise RenderingError("A tool namespace requires a name")
    members = namespace.get("tools")
    if not isinstance(members, list):
        raise RenderingError("A tool namespace requires a list of tools")
    names = set()
    for member in members:
        if not isinstance(member, dict) or member.get("type", "function") != "function":
            raise UnsupportedContextError("A tool namespace holds only function tools")
        _check_function(member)
        # The model calls a member as "<namespace>.<name>", so each name must be one
        # the model can write, and must say which member it calls.
        name = member.get("function", member)["name"]
        if not name:
            raise RenderingError("A function in a tool namespace requires a name")
        if name in names:
            raise RenderingError(f"Tool namespace {namespace['name']!r} declares {name!r} twice")
        names.add(name)


def _call(method, *args, **kwargs):
    """Run a Prime renderer call, turning its failures into RenderingErrors without payloads."""
    try:
        return method(*args, **kwargs)
    except RenderingError:
        raise
    except (ValueError, TypeError, OSError, TemplateError) as error:
        # A chat template refuses a conversation it cannot write with a TemplateError.
        summary = str(error)
        if len(summary) > 200:
            summary = summary[:200] + "..."
        raise RenderingError(
            f"{type(error).__name__} in {type(method.__self__).__name__}: {summary}"
        ) from error


# --- Prime multimodal plumbing --------------------------------------------------------


def _is_kimi(prime_renderer: Any) -> bool:
    try:
        from renderers.kimi_k25 import KimiK25Renderer
    except ImportError:  # pragma: no cover - The renderer set is pinned.
        return False
    return isinstance(prime_renderer, KimiK25Renderer)


def _placeholders(rendered: Any) -> list[tuple[int, int]]:
    data = getattr(rendered, "multi_modal_data", None)
    if data is None:
        return []
    return [(p.offset, p.length) for p in data.mm_placeholders.get("image", [])]


def _rendered_image_parts(
    rendered: Any, messages: Sequence[Message], order: Sequence[int] | None
) -> list[Message]:
    """Return the image parts in placeholder order.

    A renderer that reports the parts it rendered in ``mm_items`` wins. The GLM
    extension does, because it sorts tool results into call order. Prime's own
    renderers put processed pixels there instead, so their parts follow ``order``, the
    order in which the renderer emitted ``messages``. Qwen4, for one, sorts tool
    results into call order. Without a usable order, history order is used.
    """
    fallback = image_parts(messages)
    data = getattr(rendered, "multi_modal_data", None)
    items = data.mm_items.get("image", []) if data is not None else []
    reported = [item for item in items if is_image_part(item)]
    if reported and len(reported) == len(fallback):
        return reported
    if order is None or sorted(order) != list(range(len(messages))):
        return fallback
    return image_parts([messages[i] for i in order])


def _bridged_order(
    renderer: Any, messages: Sequence[Message], call_ids: Sequence[str] | None
) -> list[int] | None:
    """Return the order in which a bridge emits ``messages``, after the calls ``call_ids``.

    A bridge that was given the previous turn's call IDs orders the new tool results
    as a full render orders them after an assistant turn with those calls. Without
    them, a bridge keeps the order given, so the result is ``None``.
    """
    if call_ids is None:
        return None
    lead: Message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": call_id} for call_id in call_ids],
    }
    order = renderers.base.render_order(renderer, [lead, *messages])
    if order is None or order[0] != 0:
        return None
    return [index - 1 for index in order[1:]]


def _slim_multimodal(previous_prompt_input: ModelInput):
    """Return the image counts and placeholder ranges that Prime's bridge reads."""
    from renderers.base import MultiModalData, PlaceholderRange

    spans = image_placeholders(previous_prompt_input)
    return MultiModalData(
        mm_hashes={"image": [f"prior-{i}" for i in range(len(spans))]},
        mm_placeholders={"image": [PlaceholderRange(offset=o, length=n) for o, n in spans]},
        mm_items={"image": [{} for _ in spans]},
    )


def _previous_tool_call_ids(previous_messages: Sequence[Message]) -> list[str] | None:
    """Return the IDs of the calls in the last assistant message, in order.

    A renderer that sorts tool results by call ID needs them to bridge several results.
    If the caller supplies no IDs, return ``[]``. Both a full render and the bridge
    then keep the results in the order given. The result is ``None`` when the
    last message isn't an assistant turn with calls, or when only some calls have IDs.
    The renderer then bridges only what it can order without them.
    """
    if not previous_messages:
        return None
    last = previous_messages[-1]
    if last.get("role") != "assistant":
        return None
    calls = last.get("tool_calls") or []
    if not calls or not all(isinstance(call, dict) for call in calls):
        return None
    ids = [call.get("id") for call in calls]
    if all(call_id is None for call_id in ids):
        return []
    if not all(isinstance(call_id, str) and call_id for call_id in ids):
        return None
    return ids
