"""A renderer for Qwen4 that reads tool-call arguments as the model's encoder wrote them.

Qwen4 ships no Jinja chat template. Its tokenizer renders a conversation with
``encoding_qwen4.py`` from the model's repository. Prime's Qwen4 renderer writes the
same tokens, so the cookbook keeps Prime's rendering, image handling, bridge and stop
tokens. Only the parse of a call's arguments changes. The encoder writes a string
argument as it is and any other value as JSON, as the Qwen3.6 template does, so the
parse uses ``arguments.xml_arguments_as_written`` in the same way. The cookbook selects
this renderer for the Qwen4 model that Loops serves, as listed in ``COOKBOOK_RENDERERS``.

Prime's Qwen4 renderer sorts consecutive tool results into the order of the calls they
answer, so it can emit images in a different order from the history. Its ``mm_items``
hold processed pixels, not the image parts, so the cookbook adapter can't tell which
part each placeholder came from. This renderer reports the parts in the order Prime
emitted them, as the GLM extension does.
"""

from dataclasses import replace

from renderers.base import Message
from renderers.configs import Qwen4RendererConfig
from renderers.qwen4 import Qwen4Renderer, _has_multi_tool_run, _message_render_order

from loops_cookbook.llm.images import image_parts
from loops_cookbook.llm.prime import PrimeRenderer
from loops_cookbook.llm.renderer_extensions.arguments import xml_arguments_as_written


class Qwen4ArgumentsRenderer(Qwen4Renderer):
    """Extend Prime's Qwen4 renderer to read tool arguments as the encoder wrote them."""

    reads_calls_whole = True  # a block is read whole or reported, never in part

    def parse_response(self, token_ids, *, tools=None, prompt_ids=None):
        parsed = super().parse_response(token_ids, tools=tools, prompt_ids=prompt_ids)
        calls = xml_arguments_as_written(parsed.tool_calls, tools, python_scalars=False)
        return replace(parsed, tool_calls=calls)

    def render(self, messages, **kwargs):
        rendered = super().render(messages, **kwargs)
        return _with_image_parts(rendered, [messages[i] for i in _message_render_order(messages)])

    def bridge_to_next_turn(
        self,
        previous_prompt_ids,
        previous_completion_ids,
        new_messages,
        *,
        previous_tool_call_ids=None,
        **kwargs,
    ):
        result = super().bridge_to_next_turn(
            previous_prompt_ids,
            previous_completion_ids,
            new_messages,
            previous_tool_call_ids=previous_tool_call_ids,
            **kwargs,
        )
        if result is None:
            return None
        order = _bridge_order(new_messages, previous_tool_call_ids)
        return _with_image_parts(result, [new_messages[i] for i in order])


def _bridge_order(new_messages, previous_tool_call_ids):
    """Return the indices of ``new_messages`` in the order Prime's bridge emits them.

    The bridge only declines a run of several tool results that comes without
    ``previous_tool_call_ids``, so a run that reaches this point always has them.
    """
    if not _has_multi_tool_run(new_messages) or previous_tool_call_ids is None:
        return list(range(len(new_messages)))
    calls = [{"id": str(call_id)} for call_id in previous_tool_call_ids]
    synthetic: Message = {"role": "assistant", "content": "", "tool_calls": calls}
    return [index - 1 for index in _message_render_order([synthetic, *new_messages])[1:]]


def _with_image_parts(rendered, emitted):
    """Put the image parts of ``emitted``, in its order, in place of the newest image items.

    ``emitted`` is the messages this call rendered, in the order Prime emitted them.
    Their images are the last items, after any that an earlier turn carried. Prime
    only adds an item for an image it processed, so when the counts disagree, the
    rendered tokens are returned unchanged and the adapter falls back to history order.
    """
    data = rendered.multi_modal_data
    parts = image_parts(emitted)
    if data is None or not parts:
        return rendered
    items = list(data.mm_items.get("image", []))
    if sum("pixel_values" in item for item in items) != len(parts):
        return rendered
    items[len(items) - len(parts) :] = parts
    mm_items = {**data.mm_items, "image": items}
    return replace(rendered, multi_modal_data=replace(data, mm_items=mm_items))


def qwen4(tokenizer, chat_template_kwargs):
    """Build the renderer for Qwen4.

    Image parts need the model's image processor. Prime loads it from
    ``tokenizer.name_or_path`` at the pinned revision on first use.
    """
    config = Qwen4RendererConfig(**dict(chat_template_kwargs))
    return PrimeRenderer(Qwen4ArgumentsRenderer(tokenizer, config))
