"""Each extension's bridge hook leaves the conversation it reads unchanged.

``PrimeRenderer.copies_inputs`` lets the client hand over its own history without a
copy. That holds only while every ``prepare_extension`` hook reads the previous
messages and never changes them, so this test runs every hook the extensions define.
"""

import importlib
import inspect
import pkgutil
from copy import deepcopy

import pytest

from loops_cookbook.llm import renderer_extensions


def _hooked_renderers():
    found = []
    for module_info in pkgutil.iter_modules(renderer_extensions.__path__):
        module = importlib.import_module(f"{renderer_extensions.__name__}.{module_info.name}")
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ == module.__name__ and "prepare_extension" in vars(cls):
                found.append(cls)
    return found


HOOKED = _hooked_renderers()
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
        },
    }
]
PREVIOUS = [
    {"role": "user", "content": "go"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "a",
                "type": "function",
                "function": {"name": "bash", "arguments": {"command": "ls"}},
            },
            {
                "id": "b",
                "type": "function",
                "function": {"name": "bash", "arguments": {"command": "pwd"}},
            },
        ],
    },
]
# Out of call order and without names, so every hook has something to change.
NEW = [
    {"role": "tool", "tool_call_id": "b", "content": "/"},
    {"role": "tool", "tool_call_id": "a", "content": "x"},
]


def test_every_extension_with_a_hook_is_checked():
    """A hook added to a new extension is picked up here without editing this test."""
    assert {cls.__name__ for cls in HOOKED} >= {
        "DeepSeekV41Renderer",
        "GLM53Renderer",
        "MuseSparkRenderer",
    }


@pytest.mark.parametrize("cls", HOOKED, ids=lambda cls: cls.__name__)
def test_a_bridge_hook_never_changes_what_it_is_given(cls):
    previous, new, tools = deepcopy(PREVIOUS), deepcopy(NEW), deepcopy(TOOLS)
    # The hooks keep no renderer state, so an uninitialised instance runs them.
    prepared = cls.prepare_extension(object.__new__(cls), previous, new, tools)
    assert prepared != NEW
    assert (previous, new, tools) == (PREVIOUS, NEW, TOOLS)
