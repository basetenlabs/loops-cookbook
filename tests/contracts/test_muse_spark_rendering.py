"""Muse Spark Open's renderer writes the template's tokens and marks its generation tags.

Each seed builds a random conversation that reaches the template's branches: leading
system or developer instructions, timestamps, escaped text, every assistant message
shape, named and unnamed tool results, flat tools, namespaces and deferred loading,
and each option. The renderer's tokens must equal the template's, and its sampled
tokens must be exactly those inside the template's generation tags.
"""

import random

import pytest

from loops_cookbook.llm.renderer_extensions.muse_spark import (
    MuseSparkRenderer,
    MuseSparkRendererConfig,
)

from .conftest import pinned_tokenizer
from .test_muse_spark_extension import MODEL, REVISION

SEEDS = range(400)
# Text that the template escapes or that sits next to its structure.
PIECES = [
    "ls", " ", "\n", "\t", "<|", "<|eot|>", "<|start|>", "<image>", "<video>", "<audio>",
    "<", ">", "&", '"', "'", "{", "}", "[1]", "合同", "é", "🦀", "Reasoning effort",
    "reasoning strength: 3", "to=self", "<atem:invoke", "\\n", "\r\n", "x",
]  # fmt: skip
PARAMETERS = [
    None,
    {},
    {"type": "object", "properties": {"command": {"type": "string"}}},
    {"type": "object", "properties": {"n": {"type": "integer"}}, "additionalProperties": True},
    {"type": "object", "properties": {"x": {"type": "array", "items": {"type": "number"}}}},
]


@pytest.fixture(scope="module")
def tokenizer():
    return pinned_tokenizer(MODEL, REVISION, "LOOPS_MUSE_TOKENIZER_CACHE")


def text(rng, most=8):
    return "".join(rng.choice(PIECES) for _ in range(rng.randint(0, most)))


def value(rng, depth=0):
    kind = rng.choice(
        ["str", "int", "float", "bool", "null"] + (["list", "dict"] if depth < 2 else [])
    )
    if kind == "str":
        return text(rng)
    if kind == "int":
        return rng.randint(-1000, 1000)
    if kind == "float":
        return rng.choice([0.5, -2.0, 1e21, 3.25])
    if kind == "bool":
        return rng.random() < 0.5
    if kind == "null":
        return None
    if kind == "list":
        return [value(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    return {text(rng, 2) or "k": value(rng, depth + 1) for _ in range(rng.randint(0, 3))}


def function(rng, name):
    declared = {"name": name}
    if rng.random() < 0.7:
        declared["description"] = rng.choice([text(rng), "", None])
    if rng.random() < 0.8:
        declared["parameters"] = rng.choice(PARAMETERS)
    if rng.random() < 0.3:
        declared["defer_loading"] = rng.choice([True, False])
    return declared


def tools(rng):
    """Flat tools, OpenAI-wrapped or bare, and namespaces, some deferred."""
    declared, names = [], []
    for number in range(rng.randint(0, 4)):
        if rng.random() < 0.35:
            members = [
                function(rng, f"f{number}_{k}{text(rng, 1)}") for k in range(rng.randint(0, 3))
            ]
            namespace = {"type": "namespace", "name": f"ns{number}{text(rng, 1)}", "tools": [
                {"type": "function", "function": m} if rng.random() < 0.5 else m for m in members
            ]}  # fmt: skip
            if rng.random() < 0.5:
                namespace["description"] = text(rng)
            if rng.random() < 0.4:
                namespace["defer_loading"] = rng.random() < 0.8
            declared.append(namespace)
            names += [f"{namespace['name']}.{m['name']}" for m in members]
        else:
            fn = function(rng, f"tool{number}{text(rng, 1)}")
            declared.append({"type": "function", "function": fn} if rng.random() < 0.7 else fn)
            names.append(fn["name"])
    return declared, names


def content(rng):
    if rng.random() < 0.3:
        return [
            {"type": rng.choice(["text", "input_text", "output_text"]), "text": text(rng)}
            for _ in range(rng.randint(0, 3))
        ]
    return rng.choice([text(rng), "", None])


def assistant(rng, names, ids):
    message = {"role": "assistant", "content": content(rng)}
    if rng.random() < 0.5:
        message[rng.choice(["reasoning_content", "reasoning"])] = rng.choice([text(rng), ""])
    if rng.random() < 0.4:
        calls = []
        for _ in range(rng.randint(1, 3)):
            call_id = f"c{len(ids)}"
            ids.append((call_id, None))
            name = rng.choice(names) if names and rng.random() < 0.8 else text(rng, 3) or "x"
            arguments = {text(rng, 2) or "a": value(rng) for _ in range(rng.randint(0, 3))}
            calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            )
            ids[-1] = (call_id, name)
        message["tool_calls"] = calls
    elif rng.random() < 0.4:
        message["recipient"] = rng.choice(["user", "self", "commentary", "bash", text(rng, 2)])
        if rng.random() < 0.5:
            message["end_turn"] = rng.choice([True, False, None])
    return message


def conversation(rng, names):
    messages = []
    if rng.random() < 0.7:
        messages.append({"role": rng.choice(["system", "developer"]), "content": content(rng)})
    ids = []
    for _ in range(rng.randint(1, 7)):
        roll = rng.random()
        if roll < 0.3:
            user = {"role": "user", "content": content(rng)}
            if rng.random() < 0.2:
                user["render_timestamp"] = rng.random() < 0.8
                user["timestamp"] = rng.choice(["Mon 2026-10-26 09:00 UTC", text(rng), 1700000000])
            messages.append(user)
        elif roll < 0.75:
            messages.append(assistant(rng, names, ids))
        elif roll < 0.9 and ids:
            call_id, name = rng.choice(ids)
            result = {"role": "tool", "tool_call_id": call_id, "content": content(rng)}
            if rng.random() < 0.3:
                result["name"] = name
            messages.append(result)
        else:
            messages.append({"role": rng.choice(["system", "developer"]), "content": content(rng)})
    return messages


def options(rng):
    chosen = {}
    if rng.random() < 0.6:
        chosen["reasoning_effort"] = rng.choice(["low", "medium", "high", "xhigh"])
    if rng.random() < 0.3:
        chosen["cutoff_date"] = "2025-06-01"
    chosen["current_date"] = rng.choice(["2026-10-28", ""])
    if rng.random() < 0.3:
        chosen["deferred_render_mode"] = rng.choice(["tool_name_and_description", "tool_name_only"])
    return chosen


@pytest.mark.parametrize("seed", SEEDS)
def test_a_random_conversation_renders_as_the_template_does(tokenizer, seed):
    rng = random.Random(seed)
    declared, names = tools(rng)
    messages = conversation(rng, names)
    chosen = options(rng)
    prompt = rng.random() < 0.5
    expected = tokenizer.apply_chat_template(
        messages,
        tools=declared or None,
        add_generation_prompt=prompt,
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
        **chosen,
    )
    rendered = MuseSparkRenderer(tokenizer, MuseSparkRendererConfig(**chosen)).render(
        messages, tools=declared, add_generation_prompt=prompt
    )
    assert rendered.token_ids == list(expected["input_ids"])
    assert rendered.sampled_mask == [bool(flag) for flag in expected["assistant_masks"]]


def test_the_renderer_pickles_for_rendering_workers(tokenizer):
    """SFT renders a large dataset in worker processes, which get the renderer pickled."""
    import pickle

    from loops_cookbook.llm.factory import create_renderer

    from .test_muse_spark_extension import OPTIONS

    built = create_renderer(MODEL, tokenizer=tokenizer, chat_template_kwargs=OPTIONS)
    messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}]
    copy = pickle.loads(pickle.dumps(built))
    assert copy.render_conversation(messages) == built.render_conversation(messages)
