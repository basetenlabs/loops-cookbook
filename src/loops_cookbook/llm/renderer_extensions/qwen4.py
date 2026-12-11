"""A renderer for Qwen4 that reads tool-call arguments as the model's encoder wrote them.

Qwen4 ships no Jinja chat template. Its tokenizer renders a conversation with
``encoding_qwen4.py`` from the model's repository. Prime's Qwen4 renderer writes the
same tokens, so the cookbook keeps Prime's rendering, image handling, bridge and stop
tokens. Only the parse of a call's arguments changes. The encoder writes a string
argument as it is and any other value as JSON, as the Qwen3.6 template does, so the
parse uses ``arguments.xml_arguments_as_written`` in the same way. The cookbook selects
this renderer for the Qwen4 models listed in ``COOKBOOK_RENDERERS``. The FP8 repository
ships the same tokenizer and processor files as the BF16 one.
"""

from dataclasses import replace

from renderers.configs import Qwen4RendererConfig
from renderers.qwen4 import Qwen4Renderer

from loops_cookbook.llm.prime import PrimeRenderer
from loops_cookbook.llm.renderer_extensions.arguments import xml_arguments_as_written


class Qwen4ArgumentsRenderer(Qwen4Renderer):
    """Extend Prime's Qwen4 renderer to read tool arguments as the encoder wrote them."""

    reads_calls_whole = True  # a block is read whole or reported, never in part

    def parse_response(self, token_ids, *, tools=None, prompt_ids=None):
        parsed = super().parse_response(token_ids, tools=tools, prompt_ids=prompt_ids)
        calls = xml_arguments_as_written(parsed.tool_calls, tools, python_scalars=False)
        return replace(parsed, tool_calls=calls)


def qwen4(tokenizer, chat_template_kwargs):
    """Build the renderer for Qwen4.

    Image parts need the model's image processor. Prime loads it from
    ``tokenizer.name_or_path`` at the pinned revision on first use.
    """
    config = Qwen4RendererConfig(**dict(chat_template_kwargs))
    return PrimeRenderer(Qwen4ArgumentsRenderer(tokenizer, config))
