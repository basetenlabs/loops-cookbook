"""Whatever markup a model writes, its renderer reads the reply or reports it, never a crash.

Each test joins random pieces of the model's own markup, well formed or not, and parses
the result as a sampled reply. A parser that raises would fail the rollout instead of
reporting the call, so the only thing checked is that parsing returns.
"""

import random

import pytest

from loops_cookbook.llm.factory import create_renderer

from .conftest import pinned_tokenizer

SEEDS = range(500)
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}, "n": {"type": "integer"}},
            },
        },
    }
]
TASK = [{"role": "user", "content": "List the files."}]
# Text that any call might hold: a command, whitespace, JSON and a stray quote.
TEXT = ["ls", "  ", "\n", '{"a": 1}', "[1]", "7", '"', ">"]


def _never_raises(tokenizer, renderer, pieces, prefixes, seed):
    rng = random.Random(seed)
    text = "".join(rng.choice([*pieces, *TEXT]) for _ in range(rng.randint(1, 30)))
    prompt = renderer.render(TASK, TOOLS).ids
    for prefix in prefixes:
        completion = tokenizer.encode(prefix + text, add_special_tokens=False)
        renderer.parse(prompt, completion, TOOLS)


KIMI = [
    "<|open|>message<|sep|>", "<|close|>message<|sep|>", "<|end_of_msg|>",
    "<|open|>think<|sep|>", "<|close|>think<|sep|>",
    "<|open|>response<|sep|>", "<|close|>response<|sep|>",
    "<|open|>tools<|sep|>", "<|close|>tools<|sep|>",
    '<|open|>call tool="bash"<|sep|>', "<|open|>call<|sep|>", "<|close|>call<|sep|>",
    '<|open|>argument key="command"<|sep|>', '<|open|>argument key="n" type="number"<|sep|>',
    "<|close|>argument<|sep|>",
    '<|open|>json type="object"<|sep|>', "<|close|>json<|sep|>",
    "<|open|>", "<|close|>", "<|sep|>", '<|open|>x y="<|sep|>',
]  # fmt: skip


@pytest.mark.parametrize("seed", SEEDS)
def test_any_kimi_reply_parses(kimi_tokenizer, seed):
    renderer = create_renderer(kimi_tokenizer.name_or_path, tokenizer=kimi_tokenizer)
    prefixes = ("", "plan<|close|>think<|sep|><|open|>tools<|sep|>")
    _never_raises(kimi_tokenizer, renderer, KIMI, prefixes, seed)


DSML = "｜DSML｜"
DEEPSEEK = [
    f"<{DSML} calls>", f"</{DSML} calls>", f'<{DSML} invoke name="bash">\n', f"<{DSML} invoke",
    f'<{DSML} invoke name="">\n', f'<{DSML} invoke name="rm">\n', f"</{DSML} invoke>",
    f'<{DSML} parameter name="command" string="true">',
    f'<{DSML} parameter name="n" string="false">', f'<{DSML} parameter name="x" string="maybe">',
    f"</{DSML} parameter>",
    "<think>", "</think>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜deepseek_image｜>",
]  # fmt: skip


@pytest.fixture(scope="module")
def deepseek_parser(deepseek_v41):
    """Share the 1214 renderer's private tokenizer copy across all seeds for that model."""
    _, tokenizer, _ = deepseek_v41
    return tokenizer, create_renderer(tokenizer.name_or_path, tokenizer=tokenizer)


@pytest.mark.parametrize("seed", SEEDS)
def test_any_deepseek_reply_parses(deepseek_parser, seed):
    tokenizer, renderer = deepseek_parser
    _never_raises(tokenizer, renderer, DEEPSEEK, ("", "plan</think>\n\n"), seed)


GLM = [
    "<tool_call>", "</tool_call>", "bash", "<arg_key>", "</arg_key>", "<arg_value>",
    "</arg_value>", "<think>", "</think>", "<|observation|>", "<|user|>", "<|assistant|>",
]  # fmt: skip


@pytest.mark.parametrize("seed", SEEDS)
def test_any_glm_reply_parses(glm53_tokenizer, seed):
    renderer = create_renderer(
        "zai-org/GLM-5.3",
        tokenizer=glm53_tokenizer,
        renderer="loops_cookbook.llm.renderer_extensions.glm53:renderer",
    )
    _never_raises(glm53_tokenizer, renderer, GLM, ("", "plan</think>"), seed)


XML = [
    "<tool_call>", "</tool_call>", "\n<function=bash>\n", "<function=", "</function>",
    "<parameter=command>\n", "<parameter=n>\n", "<parameter=", "</parameter>",
    "<think>", "</think>", "<|im_end|>", "<|im_start|>",
]  # fmt: skip


@pytest.mark.parametrize("seed", SEEDS)
def test_any_xml_reply_parses(tool_call_model, seed):
    """Qwen and Nemotron, whose renderers come from Prime or the cookbook."""
    tokenizer, renderer, prefix = tool_call_model
    _never_raises(tokenizer, renderer, XML, ("", prefix + "plan") if prefix else ("",), seed)


MUSE = [
    "<|start|>", "<|start|>assistant", "<|start|>assistant to=bash", "<|message|>", "<|eom|>",
    "<|eot|>", "<|end_of_text|>", "<atem:function_calls>", "</atem:function_calls>",
    '<atem:invoke name="bash">\n', "<atem:invoke", "</atem:invoke>",
    '<atem:parameter name="command">', "</atem:parameter>", "<atem:",
]  # fmt: skip


@pytest.fixture(scope="module")
def muse_tokenizer():
    from .test_muse_spark_extension import MODEL, REVISION

    return pinned_tokenizer(MODEL, REVISION, "LOOPS_MUSE_TOKENIZER_CACHE")


@pytest.mark.parametrize("seed", SEEDS)
def test_any_muse_reply_parses(muse_tokenizer, seed):
    renderer = create_renderer(muse_tokenizer.name_or_path, tokenizer=muse_tokenizer)
    _never_raises(muse_tokenizer, renderer, MUSE, ("", "plan<|message|>"), seed)


INKLING2 = [
    "<|message_model|>", "<|content_thinking|>", "<|content_text|>", "<|end_message|>",
    "<|content_invoke_tool_json|>", "<|content_model_end_sampling|>", "<|message_user|>",
    "<|message_tool|>", "bash", '{"name":"bash","args":{"command":"ls"}}', '{"name":',
    '"args":', "{", "}", '{"name":"rm","args":{}}',
]  # fmt: skip


@pytest.mark.parametrize("seed", SEEDS)
def test_any_inkling2_reply_parses(inkling2_tokenizer, seed):
    renderer = create_renderer(inkling2_tokenizer.name_or_path, tokenizer=inkling2_tokenizer)
    _never_raises(inkling2_tokenizer, renderer, INKLING2, ("", "<|message_model|>"), seed)
