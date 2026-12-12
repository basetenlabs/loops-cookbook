"""Only a renderer that declares tool namespaces takes one."""

import pytest
from renderers.base import RenderedTokens

from loops_cookbook.llm.prime import PrimeRenderer
from loops_cookbook.llm.rendering import RenderingError, UnsupportedContextError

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


def function(name):
    return {"type": "function", "function": {"name": name, "parameters": {}}}


def namespace(name, *members):
    return {"type": "namespace", "name": name, "tools": [function(m) for m in members]}


@pytest.mark.parametrize(
    "tools",
    [
        [namespace("shell", "run"), namespace("shell", "kill")],
        [function("shell.run"), namespace("shell", "run")],
        [namespace("a.b", "c"), namespace("a", "b.c")],
    ],
    ids=["a namespace twice", "a flat tool and a member", "names that join the same"],
)
def test_two_declarations_the_model_calls_by_one_name_are_refused(tools):
    """A call by that name could mean either, so neither declaration is assumed."""
    inner = _Renderer(namespaces=True)
    with pytest.raises(RenderingError, match="twice"):
        PrimeRenderer(inner).render([{"role": "user", "content": "go"}], tools)
    assert inner.tools is None
