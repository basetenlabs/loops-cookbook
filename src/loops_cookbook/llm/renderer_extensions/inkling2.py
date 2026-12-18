"""The renderer for Inkling 2 Small and Mini: Prime's, selected by name, with images.

Prime's ``Inkling2Renderer`` renders, parses and bridges as the chat template does, and
the contract tests check it against the template. It is built on Prime's
``DefaultRenderer``, which the cookbook refuses from auto-detection, so the cookbook
names it here.

Prime's renderer is text-only, but the model reads images in user and tool messages.
The template writes an image as ``<|content_image|><|unused_200054|><|end_message|>``.
The inference engine widens that one ``<|unused_200054|>`` to one per 40-pixel patch,
``ceil(width / 40) * ceil(height / 40)`` of them, without resizing the image. So this
module lets Prime render the template's tokens, then widens each image's pad to that
count and reports where the pads sit.

The template names a tool result without a ``name`` after the calls with its
``tool_call_id``. Prime's bridge sees only the new messages, so before it runs,
``prepare_extension`` names each such result from the earlier calls, as the template
does. A result whose ID matches no call still renders in full.
"""

from __future__ import annotations

import hashlib
import io
import math
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal

import renderers
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from renderers.base import MultiModalData, PlaceholderRange, RenderedTokens
from renderers.configs import Inkling2RendererConfig
from renderers.default import DefaultRenderer
from renderers.inkling import _classify_part
from renderers.inkling2 import Inkling2Renderer

from loops_cookbook.llm.images import image_bytes, image_parts, is_image_part
from loops_cookbook.llm.prime import PrimeRenderer

PATCH = 40
"""The side of one image patch, in pixels. Each patch takes one token."""

_IMAGE_ROLES = ("user", "tool")


def image_tokens(width: int, height: int) -> int:
    """Return the tokens an image of this size takes, as the inference engine counts them."""
    return math.ceil(width / PATCH) * math.ceil(height / PATCH)


class Inkling2Options(BaseModel):
    """The template options that ``renderer_chat_template_kwargs`` may set.

    The template reads only ``reasoning_effort``: one of its named efforts, or a number
    from 0 to 0.99. It refuses any other value when it renders, so the renderer refuses
    it when it is built.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    reasoning_effort: (
        Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
        | Annotated[float, Field(ge=0.0, le=0.99)]
        | None
    ) = None


def renderer(tokenizer, chat_template_kwargs):
    """Build the renderer for Inkling 2, which the cookbook selects for it."""
    options = Inkling2Options(**dict(chat_template_kwargs))
    prime = renderers.create_renderer(
        tokenizer,
        Inkling2RendererConfig(),
        chat_template_kwargs=options.model_dump(exclude_none=True),
    )
    built = Inkling2ImageRenderer(tokenizer, prime.config)
    return PrimeRenderer(built, prepare_extension=built.prepare_extension)


class Inkling2ImageRenderer(Inkling2Renderer):
    """Prime's Inkling 2 renderer, with each image widened to the engine's patch count."""

    is_multimodal = True  # renderers.base.is_multimodal honours this.

    def __init__(self, tokenizer, config: Inkling2RendererConfig | None = None):
        super().__init__(tokenizer, config)
        self._content_image_id = self._special_token_id("<|content_image|>")
        self._image_pad_id = self._special_token_id("<|unused_200054|>")
        self._image_tokens_by_hash: dict[str, int] = {}

    # --- the template's tokens ---------------------------------------------------------

    def render_ids(self, messages, *, tools=None, add_generation_prompt=False) -> list[int]:
        """Return the template's tokens, with the one pad per image the template writes."""
        for message in messages:
            content = message.get("content")
            for part in content if isinstance(content, list) else ():
                kind, _ = _classify_part(part)
                if (
                    kind == "text"
                    and isinstance(part, Mapping)
                    and not isinstance(part.get("text"), str)
                ):
                    # The template writes such a part as empty text, dropping it.
                    raise ValueError("Inkling 2 takes a text part only with a string text")
                if kind == "image" and message.get("role") not in _IMAGE_ROLES:
                    raise ValueError("Inkling 2 takes images in user and tool messages only")
                if kind not in ("text", "image"):
                    raise ValueError(f"Inkling 2 does not take {kind} content")
        # Prime's own check refuses every image, so it is skipped.
        return DefaultRenderer.render_ids(
            self, messages, tools=tools, add_generation_prompt=add_generation_prompt
        )

    def _text_content_mask(self, message, ids: list[int]) -> list[bool]:
        """Mark each text body and image pad as content, part by part in template order."""
        mask = [False] * len(ids)
        content = message.get("content")
        parts = [content] if isinstance(content, str) else (content or [])
        start = 0
        for part in parts:
            kind, body = _classify_part(part)
            if kind == "image":
                marker = ids.index(self._content_image_id, start)
                if ids[marker + 1 : marker + 3] != [self._image_pad_id, self._end_message_id]:
                    raise ValueError("Inkling 2 image does not match its template span")
                mask[marker + 1] = True
                start = marker + 3
                continue
            body_ids = self._encode_ordinary(body)
            body_start = ids.index(self._content_text_id, start) + 1
            end = body_start + len(body_ids)
            if ids[body_start : end + 1] != [*body_ids, self._end_message_id]:
                raise ValueError("Inkling 2 text body does not match its template span")
            mask[body_start:end] = [True] * len(body_ids)
            start = end + 1
        return mask

    # --- rendering and bridging --------------------------------------------------------

    def prepare_extension(self, previous_messages, new_messages, tools):
        """Name each nameless tool result by its ``tool_call_id``, as the template does.

        The template joins the names of every call with that ID, in order. A result
        whose ID matches no call keeps no name, so the bridge declines it.
        """
        del tools  # the template names a result from the calls, not the declarations
        names: dict[str, list[str]] = {}
        for message in previous_messages:
            if message.get("role") != "assistant":
                continue
            for call in message.get("tool_calls") or []:
                if call_id := call.get("id"):
                    names.setdefault(call_id, []).append(call["function"]["name"])
        prepared = []
        for message in new_messages:
            called = names.get(message.get("tool_call_id") or "")
            if message.get("role") == "tool" and not message.get("name") and called:
                message = {**message, "name": "".join(called)}
            prepared.append(message)
        return prepared

    def render(self, messages, *, tools=None, add_generation_prompt=False) -> RenderedTokens:
        messages = _typed(messages)
        rendered = super().render(
            messages, tools=tools, add_generation_prompt=add_generation_prompt
        )
        return self._widen(rendered, 0, image_parts(messages), [])

    def bridge_to_next_turn(
        self,
        previous_prompt_ids,
        previous_completion_ids,
        new_messages,
        *,
        tools=None,
        previous_multi_modal_data=None,
    ) -> RenderedTokens | None:
        """Extend the sampled tokens with the new messages, and widen only their images."""
        new_messages = _typed(new_messages)
        bridged = super().bridge_to_next_turn(
            previous_prompt_ids, previous_completion_ids, new_messages, tools=tools
        )
        if bridged is None:
            return None
        start = len(previous_prompt_ids) + len(previous_completion_ids)
        earlier = (
            list(previous_multi_modal_data.mm_placeholders.get("image", ()))
            if previous_multi_modal_data is not None
            else []
        )
        return self._widen(bridged, start, image_parts(new_messages), earlier)

    def _widen(
        self,
        rendered: RenderedTokens,
        start: int,
        parts: Sequence[Mapping[str, Any]],
        earlier: list[PlaceholderRange],
    ) -> RenderedTokens:
        """Widen each image pad from ``start`` on to its image's patch count.

        ``parts`` are the images those pads stand for, in order. ``earlier`` are the
        widened runs before ``start``. They are reported first, as they are.
        """
        ids = list(rendered.token_ids)
        pads = [
            at
            for at in range(max(start, 1), len(ids))
            if ids[at] == self._image_pad_id and ids[at - 1] == self._content_image_id
        ]
        if len(pads) != len(parts):
            raise ValueError(f"rendered {len(parts)} images but found {len(pads)} image pads")
        if not pads and not earlier:
            return rendered

        columns = [
            ids,
            list(rendered.message_indices),
            list(rendered.sampled_mask),
            list(rendered.is_content),
        ]
        ranges = list(earlier)
        shift = 0
        for pad, part in zip(pads, parts, strict=True):
            count = self._image_tokens(part)
            at = pad + shift
            for column in columns:
                if column:  # a column Prime left empty stays empty
                    column[at : at + 1] = column[at : at + 1] * count
            ranges.append(PlaceholderRange(offset=at, length=count))
            shift += count - 1
        token_ids, message_indices, sampled_mask, is_content = columns
        return RenderedTokens(
            token_ids=token_ids,
            message_indices=message_indices,
            sampled_mask=sampled_mask,
            is_content=is_content,
            message_roles=rendered.message_roles,
            message_tool_names=rendered.message_tool_names,
            multi_modal_data=MultiModalData(
                mm_hashes={"image": [f"inkling2-{r.offset}" for r in ranges]},
                mm_placeholders={"image": ranges},
                mm_items={"image": [{} for _ in earlier] + [dict(part) for part in parts]},
            ),
        )

    def _image_tokens(self, part: Mapping[str, Any]) -> int:
        """Return one image's token count from its stored size, as the engine reads it."""
        raw, _ = image_bytes(part)
        key = hashlib.sha256(raw).hexdigest()
        if key not in self._image_tokens_by_hash:
            with Image.open(io.BytesIO(raw)) as image:
                self._image_tokens_by_hash[key] = image_tokens(*image.size)
        return self._image_tokens_by_hash[key]


def _typed(messages):
    """Give each image part without a type the image type, as the template needs it.

    Every renderer reads ``{"image": raw}`` as an image, but the template reads a part by
    its type.
    """
    return [
        {
            **message,
            "content": [
                {**part, "type": "image"}
                if isinstance(part, dict) and part.get("type") is None and is_image_part(part)
                else part
                for part in message["content"]
            ],
        }
        if isinstance(message.get("content"), list)
        else message
        for message in messages
    ]


__all__ = ["Inkling2ImageRenderer", "image_tokens", "renderer"]
