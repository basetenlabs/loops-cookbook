"""Every cookbook renderer bridges a tool result that has no ``name``.

OpenAI-format clients send a tool result with only its ``tool_call_id``. A template
that writes the tool's name takes it from the calls with that ID, which the bridge does
not see, so a renderer has to name the result before it bridges. One that does not
declines the bridge, and every turn of such a rollout renders the whole conversation
again. This module checks each renderer the cookbook selects by name, and fails when a
new one is added without a case here.
"""

import pytest
from support.fakes import ScriptedSampler
from support.leases import direct_llm

from loops_cookbook.llm.factory import COOKBOOK_RENDERERS, create_renderer

from .conftest import (
    DEEPSEEK_V41_MODELS,
    INKLING2_MODEL,
    INKLING2_REVISION,
    NEMOTRON_MODEL,
    NEMOTRON_REVISION,
    NEMOTRON_SUPER_VL,
    NEMOTRON_SUPER_VL_REVISIONS,
    NEMOTRON_ULTRA,
    NEMOTRON_ULTRA_REVISION,
    QWEN4_MODEL,
    QWEN4_REVISION,
    REVISION,
    VLM_CONTRACT_MODELS,
    pinned_tokenizer,
)

KIMI = "moonshotai/Kimi-K3.1-Pro"

# One checkpoint for each renderer the cookbook selects: model -> (revision, cache).
# Kimi loads through its own fixture, because its tokenizer is code in its repository.
MODELS = {
    "zai-org/GLM-5.3": (REVISION, "LOOPS_GLM_TOKENIZER_CACHE"),
    NEMOTRON_MODEL: (NEMOTRON_REVISION, "LOOPS_NEMOTRON_TOKENIZER_CACHE"),
    NEMOTRON_ULTRA: (NEMOTRON_ULTRA_REVISION, "LOOPS_NEMOTRON_TOKENIZER_CACHE"),
    NEMOTRON_SUPER_VL: (
        NEMOTRON_SUPER_VL_REVISIONS[NEMOTRON_SUPER_VL],
        "LOOPS_NEMOTRON_TOKENIZER_CACHE",
    ),
    "meta-models/Muse-Spark-Open-816B-A42B-NVFP4": (
        "75271573ed1e94a216d2e69a988c3354a4b69208",
        "LOOPS_MUSE_TOKENIZER_CACHE",
    ),
    KIMI: (None, "LOOPS_KIMI_TOKENIZER_CACHE"),
    INKLING2_MODEL: (INKLING2_REVISION, "LOOPS_INKLING_TOKENIZER_CACHE"),
    "Qwen/Qwen3.6-35B-A3B": (
        VLM_CONTRACT_MODELS["Qwen/Qwen3.6-35B-A3B"],
        "LOOPS_QWEN_TOKENIZER_CACHE",
    ),
    "Qwen/Qwen3.8-27B": (VLM_CONTRACT_MODELS["Qwen/Qwen3.8-27B"], "LOOPS_QWEN_TOKENIZER_CACHE"),
    QWEN4_MODEL: (QWEN4_REVISION, "LOOPS_QWEN_TOKENIZER_CACHE"),
    **{
        f"deepseek-ai/{model}": (revision, "LOOPS_DEEPSEEK_TOKENIZER_CACHE")
        for model, (_, revision) in DEEPSEEK_V41_MODELS.items()
    },
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
]
TASK = {"role": "user", "content": "What is in a.txt?"}
CALL = {
    "role": "assistant",
    "content": "",
    "tool_calls": [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "read_file", "arguments": {"path": "a.txt"}},
        }
    ],
}
NAMED = {"role": "tool", "tool_call_id": "call_1", "name": "read_file", "content": "hello"}
NAMELESS = {"role": "tool", "tool_call_id": "call_1", "content": "hello"}


def test_every_cookbook_renderer_has_a_case():
    """A renderer added to the cookbook's table needs a checkpoint here."""
    covered = {COOKBOOK_RENDERERS[model] for model in MODELS}
    assert set(COOKBOOK_RENDERERS.values()) <= covered


@pytest.fixture(scope="module", params=sorted(MODELS))
def renderer(request):
    model = request.param
    revision, variable = MODELS[model]
    if model == KIMI:
        tokenizer = request.getfixturevalue("kimi_tokenizer")
    else:
        tokenizer = pinned_tokenizer(model, revision, variable)
    return create_renderer(model, tokenizer=tokenizer)


def test_a_tool_result_without_a_name_bridges_as_a_named_one(renderer):
    """The bridge names the result from the call it answers, as the template does."""
    first = renderer.render([TASK], TOOLS)
    completion = _completion(renderer, CALL, TOOLS)

    def bridge(result):
        return renderer.bridge(
            first.ids,
            completion,
            [result],
            TOOLS,
            previous_messages=[TASK, CALL],
            previous_prompt_input=first.prompt_input,
        )

    named = bridge(NAMED)
    assert named is not None
    nameless = bridge(NAMELESS)
    assert nameless is not None, "the bridge declines a tool result without a name"
    assert nameless.ids == named.ids


def _completion(renderer, message, tools, results=()):
    """Return the assistant tokens that training marks as generated."""
    turn = renderer.render_conversation([TASK, message, *results], tools)
    return tuple(
        token
        for token, owner, generated in zip(turn.ids, turn.owners, turn.generated, strict=True)
        if owner == 1 and generated
    )


async def test_the_client_bridges_results_by_the_ids_it_returned(renderer, monkeypatch):
    """Answer two calls in reverse order without supplying either tool name."""
    tools = [
        *TOOLS,
        {"type": "function", "function": {**TOOLS[0]["function"], "name": "stat_file"}},
    ]
    calls = [
        {"type": "function", "function": {"name": name, "arguments": {"path": "a.txt"}}}
        for name in ("read_file", "stat_file")
    ]
    assistant = {"role": "assistant", "content": "", "tool_calls": calls}
    # GLM samples the next role marker, so the template needs the results to close the turn.
    answers = [
        {"role": "tool", "name": "read_file", "content": "hello"},
        {"role": "tool", "name": "stat_file", "content": "12 bytes"},
    ]
    completion = _completion(renderer, assistant, tools, answers)
    sampler = ScriptedSampler(
        tokens=completion, logprobs=[-0.1] * len(completion), stop_reason="stop"
    )
    chat = direct_llm(sampler, renderer).conversation()
    reply = await chat.generate(messages=[TASK], tools=tools)
    assert [call.name for call in reply.tool_calls] == ["read_file", "stat_file"]
    ids = [call.id for call in reply.tool_calls]
    assert all(ids) and len(set(ids)) == 2
    native = reply.native_message
    assert [call["id"] for call in native["tool_calls"]] == ids
    assert reply.history_message == native

    # Adding IDs to calls and their results in call order must leave the tokens unchanged.
    named = [
        {**answer, "tool_call_id": call.id}
        for answer, call in zip(answers, reply.tool_calls, strict=True)
    ]
    without_ids = {**native, "tool_calls": calls}
    original = renderer.render([TASK, without_ids, *answers], tools)
    assert renderer.render([TASK, native, *named], tools).ids == original.ids

    results = [
        {"role": "tool", "tool_call_id": result["tool_call_id"], "content": result["content"]}
        for result in reversed(named)
    ]
    full = renderer.render([TASK, native, *reversed(named)], tools)
    assert renderer.render([TASK, native, *results], tools).ids == full.ids

    def unexpected_render(*args, **kwargs):
        pytest.fail("The client rendered the whole history instead of bridging the results.")

    monkeypatch.setattr(renderer, "render", unexpected_render)
    second = await chat.generate(messages=[TASK, native, *results], tools=tools)
    prefix = reply.sample.prompt_ids + reply.sample.completion_ids
    assert second.sample.prompt_ids[: len(prefix)] == prefix
    tail = second.sample.prompt_ids[len(prefix) :]
    assert tail and tail == full.ids[-len(tail) :]
