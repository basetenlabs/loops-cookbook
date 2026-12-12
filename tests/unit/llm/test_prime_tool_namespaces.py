"""Only a renderer that declares tool namespaces takes one."""

import pytest
from renderers.base import RenderedTokens

from loops_cookbook.llm.prime import PrimeRenderer
from loops_cookbook.llm.rendering import UnsupportedContextError

NAMESPACE = {
    "type": "namespace",
    "name": "shell",
    "tools": [{"type": "function", "function": {"name": "run", "parameters": {}}}],
}


class _Renderer:
    """A Prime-like text renderer that records the tools it renders with."""

    def __init__(self, *, namespaces):
        self.tools = None
        if namespaces:
            self.renders_tool_namespaces = True

    def get_stop_token_ids(self):
        return [0]

    def render(self, messages, *, tools=None, add_generation_prompt=False):
        self.tools = tools
        return RenderedTokens(token_ids=[1], message_indices=[0], sampled_mask=[False])


def test_a_renderer_without_namespaces_refuses_one():
    """Otherwise it would declare the namespace as a function named ``shell``."""
    inner = _Renderer(namespaces=False)
    with pytest.raises(UnsupportedContextError, match="namespaces"):
        PrimeRenderer(inner).render([{"role": "user", "content": "go"}], [NAMESPACE])
    assert inner.tools is None


def test_a_renderer_with_namespaces_takes_one():
    inner = _Renderer(namespaces=True)
    PrimeRenderer(inner).render([{"role": "user", "content": "go"}], [NAMESPACE])
    assert inner.tools == [NAMESPACE]
