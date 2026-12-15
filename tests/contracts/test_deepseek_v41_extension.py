"""DeepSeek-V4.1 renderer: template parity, images, the bridge and the parser."""

import importlib.util
import io
import itertools
import json
import os
import random
from copy import deepcopy
from pathlib import Path

import pytest

from loops_cookbook.llm.factory import create_renderer
from loops_cookbook.llm.renderer_extensions import deepseek_v41 as extension
from loops_cookbook.llm.renderer_extensions.deepseek_v41 import (
    DeepSeekV41Renderer1214,
    image_tokens,
)
from loops_cookbook.llm.rendering import RenderingError

from .conftest import DEEPSEEK_V41_MODELS, pinned_snapshot, pinned_tokenizer

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            },
        },
    },
    {"name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
]


def call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


ASSISTANT_WITH_CALLS = {
    "role": "assistant",
    "content": "",
    "reasoning_content": "I need two tools.",
    "tool_calls": [
        call("a", "get_weather", {"city": "Paris", "days": 2}),
        call("b", "bash", {"cmd": "ls\n  -la "}),
    ],
}
HISTORIES = [
    [{"role": "user", "content": "Hi"}],
    [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!", "reasoning_content": "greet"},
        {"role": "user", "content": "Again"},
    ],
    [
        {"role": "user", "content": "Weather?"},
        ASSISTANT_WITH_CALLS,
        {"role": "tool", "tool_call_id": "b", "content": "files"},
        {"role": "tool", "tool_call_id": "a", "content": "sunny"},
    ],
    [
        {"role": "user", "content": "q1"},
        {
            "role": "assistant",
            "content": "a1",
            "reasoning_content": "r1",
            "tool_calls": [call("a", "bash", {"cmd": "x"})],
        },
        {"role": "tool", "tool_call_id": "a", "content": "out"},
        {"role": "assistant", "content": "done", "reasoning_content": "r2"},
        {"role": "user", "content": "q2"},
    ],
    [
        {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
        {"role": "user", "content": "c"},
        {"role": "assistant", "content": "x"},
        {"role": "user", "content": "d"},
    ],
    [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "x", "reasoning_content": "r"},
    ],
    [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": "ok",
            "reasoning_content": "think1",
            "tool_calls": [call("a", "bash", {"cmd": "x"})],
        },
        {"role": "tool", "tool_call_id": "a", "content": "res"},
        {"role": "user", "content": []},
        {"role": "assistant", "content": "done", "reasoning_content": "think2"},
    ],
    [
        {"role": "user", "content": "hi"},
        {"role": "user", "content": []},
        {"role": "assistant", "content": "x"},
        {"role": "user", "content": []},
    ],
]
OPTIONS = [
    {},
    {"enable_thinking": False},
    {"reasoning_effort": "max", "drop_thinking": False},
    {"reasoning_effort": 30},
]


def template_ids(tokenizer, messages, tools=None, *, add_generation_prompt=True, **options):
    text = tokenizer.apply_chat_template(
        deepcopy(messages),
        tools=tools,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        **options,
    )
    return tokenizer.encode(text, add_special_tokens=False)


@pytest.mark.parametrize(
    ("history", "tools", "options", "generation"),
    list(itertools.product(HISTORIES, [None, TOOLS], OPTIONS, [True, False])),
)
def test_prompts_are_the_templates_tokens(deepseek_v41, history, tools, options, generation):
    _, tokenizer, _ = deepseek_v41
    original = deepcopy(history)
    inner = create_renderer(
        tokenizer.name_or_path, tokenizer=tokenizer, chat_template_kwargs=options
    )._renderer
    rendered = inner.render(history, tools=tools, add_generation_prompt=generation)
    expected = template_ids(tokenizer, history, tools, add_generation_prompt=generation, **options)
    assert rendered.token_ids == expected
    assert len(rendered.message_indices) == len(rendered.sampled_mask) == len(expected)
    assert history == original


def test_the_cookbook_selects_it_by_name(deepseek_v41):
    variant, tokenizer, _ = deepseek_v41
    renderer = create_renderer(tokenizer.name_or_path, tokenizer=tokenizer)
    assert renderer._renderer.variant == variant
    assert isinstance(renderer._renderer, DeepSeekV41Renderer1214) is (variant == "1214")
    assert renderer.supports_images


def test_the_vision_config_is_the_checkpoints(deepseek_v41):
    _, tokenizer, config = deepseek_v41
    vision = config["vision_config"]
    assert config["image_token_id"] == tokenizer.convert_tokens_to_ids(extension.IMAGE)
    assert (
        vision["patch_size"],
        vision["downsample_ratio"],
        vision["max_image_tokens"],
        vision["min_pixels"],
        vision["max_wh_ratio"],
    ) == (
        extension.PATCH_SIZE,
        extension.DOWNSAMPLE_RATIO,
        extension.MAX_IMAGE_TOKENS,
        extension.MIN_PIXELS,
        None,
    )


def png(width, height):
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 30, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def image(width, height):
    return {"type": "image", "image": png(width, height)}


IMAGE_HISTORIES = [
    [{"role": "user", "content": [image(640, 480), {"type": "text", "text": "What is this?"}]}],
    [
        {"role": "system", "content": "Look closely."},
        {"role": "user", "content": [image(100, 100)]},
        {"role": "user", "content": [image(64, 900), image(4000, 3000)]},
    ],
    [
        {"role": "user", "content": "Screens?"},
        ASSISTANT_WITH_CALLS,
        {"role": "tool", "tool_call_id": "b", "content": [image(300, 200)]},
        {
            "role": "tool",
            "tool_call_id": "a",
            "content": [{"type": "text", "text": "x"}, image(50, 70)],
        },
    ],
]


@pytest.mark.parametrize("history", IMAGE_HISTORIES)
def test_images_are_the_templates_with_each_image_expanded(deepseek_v41, history):
    from baseten.loops.models import ImageChunk
    from PIL import Image

    _, tokenizer, _ = deepseek_v41
    renderer = create_renderer(tokenizer.name_or_path, tokenizer=tokenizer)
    prompt = renderer.render(history, TOOLS)
    chunks = [chunk for chunk in prompt.prompt_input.chunks if isinstance(chunk, ImageChunk)]
    sizes = [Image.open(io.BytesIO(chunk.data)).size for chunk in chunks]
    assert [chunk.expected_tokens for chunk in chunks] == [image_tokens(*s) for s in sizes]
    image_id = tokenizer.convert_tokens_to_ids(extension.IMAGE)
    expected, counts = [], iter(chunk.expected_tokens for chunk in chunks)
    for token in template_ids(tokenizer, history, TOOLS):
        expected.extend([token] * next(counts) if token == image_id else [token])
    assert list(prompt.ids) == expected
    assert next(counts, None) is None


def test_tool_result_images_follow_the_call_order(deepseek_v41):
    from baseten.loops.models import ImageChunk
    from PIL import Image

    _, tokenizer, _ = deepseek_v41
    renderer = create_renderer(tokenizer.name_or_path, tokenizer=tokenizer)
    prompt = renderer.render(IMAGE_HISTORIES[2], TOOLS)
    chunks = [chunk for chunk in prompt.prompt_input.chunks if isinstance(chunk, ImageChunk)]
    # Call "a" comes first, so its result's 50x70 image renders first.
    assert [Image.open(io.BytesIO(chunk.data)).size for chunk in chunks] == [(50, 70), (300, 200)]


@pytest.mark.parametrize("where", ["user", "reasoning", "tool"])
def test_text_holding_the_image_token_is_refused(deepseek_v41, where):
    _, tokenizer, _ = deepseek_v41
    renderer = create_renderer(tokenizer.name_or_path, tokenizer=tokenizer)
    text = f"see {extension.IMAGE}"
    history = {
        "user": [{"role": "user", "content": text}],
        "reasoning": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "x", "reasoning_content": text},
            {"role": "user", "content": "q"},
        ],
        "tool": [{"role": "user", "content": "q"}, {"role": "tool", "content": text}],
    }[where]
    with pytest.raises(RenderingError, match="image parts"):
        renderer.render(history)


def flat(model_input):
    """Return the chunks with adjacent text merged, since the bridge keeps the completion apart."""
    from baseten.loops.models import EncodedTextChunk

    merged = []
    for chunk in model_input.chunks:
        if isinstance(chunk, EncodedTextChunk) and merged and isinstance(merged[-1], list):
            merged[-1].extend(chunk.tokens)
        elif isinstance(chunk, EncodedTextChunk):
            merged.append(list(chunk.tokens))
        else:
            merged.append(chunk)
    return merged


def sampled(renderer, history, assistant, tools):
    """Return the prompt for ``history`` and the completion the model sampled as ``assistant``."""
    prompt = renderer.render(history, tools)
    full = renderer.render_conversation([*history, assistant], tools)
    assert full.ids[: len(prompt.ids)] == prompt.ids
    return prompt, full.ids[len(prompt.ids) :]


BRIDGES = [
    # Declared tools keep all reasoning, so the bridge always extends the sampled turn.
    pytest.param({}, TOOLS, HISTORIES[2][2:], True, id="tools"),
    # Without tools, V4.1 starts a turn at a tool result and drops the reasoning.
    # 1017 and 1214 keep it.
    pytest.param({}, (), HISTORIES[2][2:], ("1017", "1214"), id="tool results without tools"),
    pytest.param({}, (), [{"role": "user", "content": "more"}], False, id="new user turn"),
    pytest.param(
        {"drop_thinking": False}, (), [{"role": "user", "content": "more"}], True, id="kept"
    ),
    pytest.param({"enable_thinking": False}, (), [{"role": "user", "content": "more"}], True),
    pytest.param({}, TOOLS, [IMAGE_HISTORIES[0][0]], True, id="image"),
]


@pytest.mark.parametrize(("options", "tools", "new", "bridges"), BRIDGES)
def test_the_bridge_extends_the_sampled_turn_as_a_full_render(
    deepseek_v41, options, tools, new, bridges
):
    variant, tokenizer, _ = deepseek_v41
    renderer = create_renderer(
        tokenizer.name_or_path, tokenizer=tokenizer, chat_template_kwargs=options
    )
    history, assistant = HISTORIES[2][:1], HISTORIES[2][1]
    prompt, completion = sampled(renderer, history, assistant, tools)
    result = renderer.bridge(
        prompt.ids,
        completion,
        new,
        tools,
        previous_messages=[*history, assistant],
        previous_prompt_input=prompt.prompt_input,
    )
    if bridges is True or (isinstance(bridges, tuple) and variant in bridges):
        full = renderer.render([*history, assistant, *new], tools)
        assert result is not None
        assert result.ids == full.ids
        assert flat(result.prompt_input) == flat(full.prompt_input)
    else:
        assert result is None


def test_the_bridge_closes_a_turn_cut_off_in_its_reasoning(deepseek_v41):
    _, tokenizer, _ = deepseek_v41
    renderer = create_renderer(tokenizer.name_or_path, tokenizer=tokenizer)
    history = HISTORIES[2][:1]
    prompt = renderer.render(history, TOOLS)
    cut = renderer.tokenize("I am still thinking")
    result = renderer.bridge(
        prompt.ids,
        cut,
        [{"role": "user", "content": "go on"}],
        TOOLS,
        previous_messages=history,
        previous_prompt_input=prompt.prompt_input,
    )
    closed = {"role": "assistant", "content": "", "reasoning_content": "I am still thinking"}
    full = renderer.render([*history, closed, {"role": "user", "content": "go on"}], TOOLS)
    assert result is not None and result.ids == full.ids


def test_the_parser_reads_back_what_the_template_wrote(deepseek_v41):
    _, tokenizer, _ = deepseek_v41
    renderer = create_renderer(tokenizer.name_or_path, tokenizer=tokenizer)
    history = HISTORIES[2][:1]
    assistant = {
        "role": "assistant",
        "content": "Checking.",
        "reasoning_content": "  plan\n",
        "tool_calls": [
            call("a", "get_weather", {"city": "7", "days": 2}),
            call("b", "bash", {"cmd": "cat <<EOF\n  x\nEOF\n"}),
            call("c", "bash", {"cmd": {"nested": [1, None]}}),
        ],
    }
    prompt, completion = sampled(renderer, history, assistant, TOOLS)
    parsed = renderer.parse(prompt.ids, completion, TOOLS)
    assert parsed.native_message == {
        "role": "assistant",
        "content": "Checking.",
        "reasoning_content": "  plan\n",
        "tool_calls": [
            {"type": "function", "function": call["function"]} for call in assistant["tool_calls"]
        ],
    }
    assert [call.status for call in parsed.tool_calls] == ["ok", "ok", "ok"]


def test_the_parser_reports_a_call_it_cannot_read_whole(deepseek_v41):
    _, tokenizer, _ = deepseek_v41
    renderer = create_renderer(tokenizer.name_or_path, tokenizer=tokenizer)
    history = HISTORIES[2][:1]
    prompt = renderer.render(history, TOOLS)
    unknown = renderer.tokenize(
        'r</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="rm">\n'
        '<｜DSML｜ parameter name="x" string="false">not json</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>"
    )
    parsed = renderer.parse(prompt.ids, unknown, TOOLS)
    assert [call.status for call in parsed.tool_calls] == ["unknown_tool"]
    assert parsed.tool_calls[0].arguments == {"x": "not json"}
    assert parsed.native_message is not None
    cut = renderer.tokenize('r</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="bash">\n')
    parsed = renderer.parse(prompt.ids, cut, TOOLS)
    assert [call.status for call in parsed.tool_calls] == ["unclosed_block"]
    assert parsed.native_message is None


P = "｜DSML｜ parameter"


@pytest.mark.parametrize(
    "parameters",
    [
        pytest.param(
            f'<{P} name="a" string="true">x\n<{P} name="b" string="true">y</{P}>', id="unclosed"
        ),
        pytest.param(
            f'<{P} name="a" string="maybe">x</{P}>\n<{P} name="b" string="true">y</{P}>',
            id="bad flag",
        ),
        pytest.param(f'<{P} name="" string="true">x</{P}>', id="empty name"),
    ],
)
def test_the_parser_never_reads_overrun_markup_as_a_call(deepseek_v41, parameters):
    _, tokenizer, _ = deepseek_v41
    renderer = create_renderer(tokenizer.name_or_path, tokenizer=tokenizer)
    prompt = renderer.render(HISTORIES[2][:1], TOOLS)
    completion = renderer.tokenize(
        f'r</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="bash">\n{parameters}\n'
        "</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>"
    )
    parsed = renderer.parse(prompt.ids, completion, TOOLS)
    assert [call.status for call in parsed.tool_calls] == ["malformed_structure"]
    assert parsed.native_message is None


REFUSED = [
    pytest.param(
        [{"role": "user", "content": "q"}, {"role": "system", "content": "mid"}], id="late system"
    ),
    pytest.param(
        [{"role": "system", "content": [image(10, 10)]}, {"role": "user", "content": "q"}],
        id="system image",
    ),
    pytest.param(
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [call("a", "bash", '{"cmd": "x"}')]},
        ],
        id="string arguments",
    ),
    pytest.param(
        [{"role": "user", "content": "q"}, {"role": "tool", "tool_call_id": "a", "content": None}],
        id="no tool content",
    ),
]


@pytest.mark.parametrize("history", REFUSED)
def test_what_agents_do_not_send_is_refused(deepseek_v41, history):
    _, tokenizer, _ = deepseek_v41
    renderer = create_renderer(tokenizer.name_or_path, tokenizer=tokenizer)
    with pytest.raises(RenderingError):
        renderer.render(history)


@pytest.mark.parametrize("seed", range(100))
def test_random_calls_parse_back_to_themselves(deepseek_v41, seed):
    """Arguments of every schema shape, written by the template, read back with their types.

    The template flags each value as a string or not, so a string reads back as a string
    whatever the schema says. Only a value holding the call's own markup is left out.
    """
    from .test_tool_argument_round_trip import TOOLS as SHAPES
    from .test_tool_argument_round_trip import random_arguments, same

    _, tokenizer, _ = deepseek_v41
    renderer = create_renderer(tokenizer.name_or_path, tokenizer=tokenizer)
    arguments = random_arguments(random.Random(seed), ("｜DSML｜",))
    history = [{"role": "user", "content": "Go."}]
    assistant = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Act.",
        "tool_calls": [call("a", "act", arguments)],
    }
    prompt = template_ids(tokenizer, history, SHAPES)
    full = template_ids(tokenizer, [*history, assistant], SHAPES, add_generation_prompt=False)
    assert full[: len(prompt)] == prompt
    parsed = renderer.parse(prompt, full[len(prompt) :], SHAPES)
    [read] = parsed.tool_calls
    assert read.status.value == "ok"
    assert same(read.arguments, arguments), (read.arguments, arguments)
    rendered = renderer.render_conversation([*history, parsed.native_message], SHAPES)
    assert list(rendered.ids) == full


# --- DeepSeek-V4.1-Flash-1214 literal and grounding tokenization ----------------------

REPO_1214 = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
REVISION_1214 = DEEPSEEK_V41_MODELS["DeepSeek-V4.1-Flash-1214"][1]


@pytest.fixture(scope="module")
def deepseek_1214_tokenizer():
    return pinned_tokenizer(REPO_1214, REVISION_1214, "LOOPS_DEEPSEEK_TOKENIZER_CACHE")


@pytest.fixture(scope="module")
def deepseek_1214_encoding(deepseek_1214_tokenizer):
    """Load 1214's authoritative ``encoding/encoding.py`` when available in cache or CI."""
    cache = os.environ.get("LOOPS_DEEPSEEK_TOKENIZER_CACHE")
    if cache:
        path = pinned_snapshot(cache, REPO_1214, REVISION_1214) / "encoding" / "encoding.py"
        if not path.is_file():
            pytest.skip("cached DeepSeek-V4.1-Flash-1214 snapshot omits encoding/encoding.py")
    elif os.environ.get("LOOPS_DOWNLOAD_CONTRACT_MODELS"):
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(REPO_1214, "encoding/encoding.py", revision=REVISION_1214))
    else:
        pytest.skip("set LOOPS_DEEPSEEK_TOKENIZER_CACHE or LOOPS_DOWNLOAD_CONTRACT_MODELS=1")
    spec = importlib.util.spec_from_file_location("deepseek_v41_1214_encoding", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _encode_with_1214_reference(encoding, tokenizer, messages, tools=None, **options):
    msgs = deepcopy(messages)
    if tools:
        oai_tools = [t if "function" in t else {"type": "function", "function": t} for t in tools]
        if msgs[0]["role"] == "system":
            msgs[0]["tools"] = oai_tools
        else:
            msgs.insert(0, {"role": "system", "content": "", "tools": oai_tools})
    for msg in msgs:
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                if isinstance(tc["function"]["arguments"], dict):
                    tc["function"]["arguments"] = json.dumps(
                        tc["function"]["arguments"], ensure_ascii=False
                    )
    prompt = encoding.encode_messages(
        msgs,
        thinking_mode="thinking" if options.get("enable_thinking", True) else "chat",
        drop_thinking=options.get("drop_thinking", True),
        reasoning_effort=options.get("reasoning_effort", "high"),
    )
    return encoding.tokenize_prompt(prompt, tokenizer)


def test_1214_encodes_control_token_spellings_in_user_and_tool_text_literally(
    deepseek_1214_tokenizer,
):
    tokenizer = deepseek_1214_tokenizer
    renderer = create_renderer(
        REPO_1214, tokenizer=tokenizer, chat_template_kwargs={"enable_thinking": False}
    )
    quoted = "Explain <think>, ｜DSML｜, <｜User｜>, <｜end▁of▁sentence｜> and <｜ref｜>."
    prompt = renderer.render([{"role": "user", "content": quoted}])
    ids = list(prompt.ids)
    # Only the template's own BOS, USER, ASSISTANT and </think> carry control token IDs.
    assert ids[0] == tokenizer.convert_tokens_to_ids(extension.BOS)
    assert ids.count(tokenizer.convert_tokens_to_ids(extension.USER)) == 1
    assert ids.count(tokenizer.convert_tokens_to_ids(extension.ASSISTANT)) == 1
    assert ids[-2:] == [
        tokenizer.convert_tokens_to_ids(extension.ASSISTANT),
        tokenizer.convert_tokens_to_ids(extension.THINK_END),
    ]
    for token in (extension.THINK_START, extension.EOS, extension._DSML, "<｜ref｜>"):
        assert tokenizer.convert_tokens_to_ids(token) not in ids
    assert tokenizer.decode(ids, skip_special_tokens=False) == tokenizer.apply_chat_template(
        [{"role": "user", "content": quoted}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def test_1214_preserves_grounding_tokens_only_in_assistant_turns(deepseek_1214_tokenizer):
    tokenizer = deepseek_1214_tokenizer
    renderer = create_renderer(REPO_1214, tokenizer=tokenizer)
    quoted = "<｜ref｜>item<｜/ref｜> <think> ｜DSML｜"
    history = [
        {"role": "user", "content": quoted},
        {
            "role": "assistant",
            "content": "<｜box｜>1,2<｜/box｜>",
            "reasoning_content": "Locate <｜point｜>3,4<｜/point｜> and <think>.",
            "tool_calls": [call("a", "bash", {"cmd": quoted})],
        },
        {"role": "tool", "tool_call_id": "a", "content": quoted},
    ]
    prompt = renderer.render(history, TOOLS)
    ids = list(prompt.ids)
    # Grounding tokens appear as control IDs once each, only from the assistant turn.
    for token in (
        "<｜ref｜>",
        "<｜/ref｜>",
        "<｜box｜>",
        "<｜/box｜>",
        "<｜point｜>",
        "<｜/point｜>",
    ):
        assert ids.count(tokenizer.convert_tokens_to_ids(token)) == 1
    # Assistant reasoning + tool argument <think> stays literal; only the prompt markers count.
    # _TOOLS_HEADER has 2 <think> tokens and the two assistant headers add 2 more = 4 total.
    assert ids.count(tokenizer.convert_tokens_to_ids(extension.THINK_START)) == 4


def test_1214_bridge_keeps_literal_tokenization_across_turns(deepseek_1214_tokenizer):
    tokenizer = deepseek_1214_tokenizer
    renderer = create_renderer(REPO_1214, tokenizer=tokenizer)
    quoted = "Output: <think> ｜DSML｜ <｜Assistant｜> <｜ref｜>x<｜/ref｜> <｜end▁of▁sentence｜>"
    history = [{"role": "user", "content": quoted}]
    assistant = {
        "role": "assistant",
        "content": "<｜box｜>0,0<｜/box｜>",
        "reasoning_content": "Check <｜polygon｜>1,2<｜/polygon｜>.",
        "tool_calls": [call("a", "bash", {"cmd": "echo <｜ref｜>ok<｜/ref｜>"})],
    }
    prompt, completion = sampled(renderer, history, assistant, TOOLS)
    parsed = renderer.parse(prompt.ids, completion, TOOLS)
    assert parsed.native_message == {
        "role": "assistant",
        "content": "<｜box｜>0,0<｜/box｜>",
        "reasoning_content": "Check <｜polygon｜>1,2<｜/polygon｜>.",
        "tool_calls": [{"type": "function", "function": assistant["tool_calls"][0]["function"]}],
    }
    new = [{"role": "tool", "tool_call_id": "a", "content": quoted}]
    bridged = renderer.bridge(
        prompt.ids,
        completion,
        new,
        TOOLS,
        previous_messages=[*history, assistant],
        previous_prompt_input=prompt.prompt_input,
    )
    full = renderer.render([*history, assistant, *new], TOOLS)
    assert bridged is not None
    assert bridged.ids == full.ids


def test_1214_images_with_literal_special_tokens_match_expansion(deepseek_1214_tokenizer):
    from baseten.loops.models import ImageChunk

    tokenizer = deepseek_1214_tokenizer
    renderer = create_renderer(
        REPO_1214, tokenizer=tokenizer, chat_template_kwargs={"enable_thinking": False}
    )
    history = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare <think> and <｜ref｜>:"},
                image(100, 100),
                image(640, 480),
            ],
        }
    ]
    prompt = renderer.render(history)
    ids = list(prompt.ids)
    chunks = [chunk for chunk in prompt.prompt_input.chunks if isinstance(chunk, ImageChunk)]
    assert [chunk.expected_tokens for chunk in chunks] == [
        image_tokens(100, 100),
        image_tokens(640, 480),
    ]
    image_id = tokenizer.convert_tokens_to_ids(extension.IMAGE)
    assert ids.count(image_id) == image_tokens(100, 100) + image_tokens(640, 480)
    assert tokenizer.convert_tokens_to_ids(extension.THINK_START) not in ids
    assert tokenizer.convert_tokens_to_ids("<｜ref｜>") not in ids


@pytest.mark.parametrize("options", OPTIONS)
def test_1214_matches_encoding_py_tokenize_prompt(
    deepseek_1214_tokenizer, deepseek_1214_encoding, options
):
    """Compare token-for-token against 1214's authoritative ``encoding/encoding.py``."""
    tokenizer = deepseek_1214_tokenizer
    renderer = create_renderer(REPO_1214, tokenizer=tokenizer, chat_template_kwargs=options)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Inspect <think>, ｜DSML｜ and <｜ref｜>.",
                "parameters": {
                    "type": "object",
                    "properties": {"target": {"type": "string"}},
                },
            },
        }
    ]
    quoted = "<｜ref｜>item<｜/ref｜> <think> </think> ｜DSML｜ <｜User｜> <｜end▁of▁sentence｜>"
    history = [
        {"role": "system", "content": f"System with {quoted}"},
        {"role": "user", "content": quoted},
        {
            "role": "assistant",
            "content": "<｜box｜>1,2<｜/box｜> and <think>",
            "reasoning_content": "Plan <｜point｜>3,4<｜/point｜> with ｜DSML｜",
            "tool_calls": [call("call_1", "lookup", {"target": quoted})],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": quoted},
    ]
    rendered = renderer.render(history, tools)
    expected = _encode_with_1214_reference(
        deepseek_1214_encoding, tokenizer, history, tools=tools, **options
    )
    assert list(rendered.ids) == expected


QUOTED_COMPLETE_DSML = (
    "Here is an example:\n\n"
    "<｜DSML｜ calls>\n"
    '<｜DSML｜ invoke name="bash">\n'
    '<｜DSML｜ parameter name="cmd" string="true">ls</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n"
    "</｜DSML｜ calls>"
)
QUOTED_INCOMPLETE_DSML = (
    'Do not emit <｜DSML｜ calls> or <｜DSML｜ invoke name="bash"> in prose. Keep reading.'
)


@pytest.mark.parametrize(
    ("enable_thinking", "reasoning", "content"),
    [
        pytest.param(True, "Quote the syntax.", QUOTED_COMPLETE_DSML, id="complete-thinking"),
        pytest.param(False, None, QUOTED_COMPLETE_DSML, id="complete-chat"),
        pytest.param(
            True,
            f"Mention <｜DSML｜ calls> and <｜DSML｜ invoke first.\n{QUOTED_INCOMPLETE_DSML}",
            QUOTED_INCOMPLETE_DSML,
            id="incomplete-thinking",
        ),
        pytest.param(False, None, QUOTED_INCOMPLETE_DSML, id="incomplete-chat"),
    ],
)
def test_1214_literal_dsml_markup_in_reply_round_trips_as_text(
    deepseek_1214_tokenizer, enable_thinking, reasoning, content
):
    tokenizer = deepseek_1214_tokenizer
    renderer = create_renderer(
        REPO_1214,
        tokenizer=tokenizer,
        chat_template_kwargs={"enable_thinking": enable_thinking},
    )
    history = [{"role": "user", "content": "Show the DSML syntax."}]
    assistant: dict[str, object] = {"role": "assistant", "content": content}
    if reasoning is not None:
        assistant["reasoning_content"] = reasoning
    prompt, completion = sampled(renderer, history, assistant, TOOLS)
    assert tokenizer.convert_tokens_to_ids(extension._DSML) not in completion
    parsed = renderer.parse(prompt.ids, completion, TOOLS)
    assert parsed.tool_calls == ()
    assert parsed.reasoning_complete is True
    assert parsed.native_message == assistant
    rerendered = renderer.render_conversation([*history, parsed.native_message], TOOLS)
    assert list(rerendered.ids) == [*prompt.ids, *completion]


def test_1214_real_tool_call_with_literal_dsml_in_prose_and_arguments_round_trips(
    deepseek_1214_tokenizer,
):
    tokenizer = deepseek_1214_tokenizer
    renderer = create_renderer(REPO_1214, tokenizer=tokenizer)
    history = [{"role": "user", "content": "Document DSML and run a check."}]
    assistant = {
        "role": "assistant",
        "reasoning_content": f"Plan around <｜DSML｜ calls>: {QUOTED_INCOMPLETE_DSML}",
        "content": QUOTED_COMPLETE_DSML,
        "tool_calls": [
            call(
                "call_1",
                "bash",
                {
                    "cmd": QUOTED_COMPLETE_DSML,
                    "note": f"prefix </｜DSML｜ parameter> {QUOTED_INCOMPLETE_DSML}",
                    "count": 2,
                },
            )
        ],
    }
    prompt, completion = sampled(renderer, history, assistant, TOOLS)
    parsed = renderer.parse(prompt.ids, completion, TOOLS)
    assert [tc.status for tc in parsed.tool_calls] == ["ok"]
    assert parsed.reasoning_complete is True
    assert parsed.native_message == {
        "role": "assistant",
        "content": assistant["content"],
        "reasoning_content": assistant["reasoning_content"],
        "tool_calls": [{"type": "function", "function": assistant["tool_calls"][0]["function"]}],
    }
    rerendered = renderer.render_conversation([*history, parsed.native_message], TOOLS)
    assert list(rerendered.ids) == [*prompt.ids, *completion]

    # Bridging after a turn that quoted DSML still matches a full render token for token.
    new = [{"role": "tool", "tool_call_id": "call_1", "content": QUOTED_COMPLETE_DSML}]
    bridged = renderer.bridge(
        prompt.ids,
        completion,
        new,
        TOOLS,
        previous_messages=[*history, assistant],
        previous_prompt_input=prompt.prompt_input,
    )
    full = renderer.render([*history, assistant, *new], TOOLS)
    assert bridged is not None
    assert bridged.ids == full.ids
