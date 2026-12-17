"""Every cookbook renderer bridges a tool result that has no ``name``.

OpenAI-format clients send a tool result with only its ``tool_call_id``. A template
that writes the tool's name takes it from the calls with that ID, which the bridge does
not see, so a renderer has to name the result before it bridges. One that does not
declines the bridge, and every turn of such a rollout renders the whole conversation
again. This module checks each renderer the cookbook selects by name, and fails when a
new one is added without a case here.
"""

import pytest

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
    turn = renderer.render_conversation([TASK, CALL], TOOLS)
    # The call as the model samples it: the tokens training marks as generated.
    completion = tuple(
        token
        for token, owner, generated in zip(turn.ids, turn.owners, turn.generated, strict=True)
        if owner == 1 and generated
    )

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
