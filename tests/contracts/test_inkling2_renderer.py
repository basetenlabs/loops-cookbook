"""Inkling 2 Small's renderer against the model's own chat template and tokenizer.

Prime renders, parses and bridges Inkling 2, and the cookbook selects its renderer by
name and widens each image to the engine's patch count. Every prompt, training mask,
parsed reply and bridge here is compared with the template's own tokens for the same
conversation, with each image's pad widened as the inference engine widens it.
"""

import copy
import random

import pytest
from baseten.loops.models import ModelInput
from support.images import lettered_png, pil

from loops_cookbook.llm.factory import create_renderer, describe
from loops_cookbook.llm.renderer_extensions.inkling2 import Inkling2ImageRenderer, image_tokens
from loops_cookbook.llm.rendering import RenderingError

from .conftest import INKLING2_MODEL
from .test_tool_argument_round_trip import TOOLS as ACT_TOOLS
from .test_tool_argument_round_trip import random_arguments, same

BASH = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a command.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}, "timeout": {"type": "integer"}},
            "required": ["command"],
        },
    },
}
WRITE = {
    "type": "function",
    "function": {
        "name": "write",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        },
    },
}
TOOLS = [BASH, WRITE]
SYSTEM = {"role": "system", "content": "You are a lawyer."}
TASK = {"role": "user", "content": "List the files."}


def call(n, name, arguments):
    return {"id": f"c{n}", "type": "function", "function": {"name": name, "arguments": arguments}}


def text(body):
    return {"type": "text", "text": body}


ARGUMENTS = {
    "command": "  ls -la\n\tcd /tmp  ",
    "timeout": 30,
    "ratio": 0.25,
    "flag": True,
    "nothing": None,
    "items": [1, "two", {"three": 3}],
    "nested": {"z": 1, "a": [True, None]},
    "text": "Résumé — 合同 ✓",
    "json": '{"a": 1}',
    "quotes": 'say "hi"\\n',
}
CONVERSATIONS = {
    "an answer": [
        SYSTEM,
        TASK,
        {"role": "assistant", "content": "a.txt", "reasoning_content": "Easy."},
    ],
    "no system message": [TASK, {"role": "assistant", "content": "a.txt"}],
    "a tool cycle": [
        SYSTEM,
        TASK,
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Run ls.",
            "tool_calls": [call(1, "bash", {"command": "ls", "timeout": 30})],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": "a.txt"},
        {"role": "assistant", "content": "One file.", "reasoning_content": "Done."},
    ],
    "two calls after text": [
        SYSTEM,
        TASK,
        {
            "role": "assistant",
            "content": "Checking.",
            "tool_calls": [
                call(1, "bash", {"command": "ls"}),
                call(2, "write", {"path": "x", "content": "y\n"}),
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": "a.txt"},
        {"role": "tool", "tool_call_id": "c2", "name": "write", "content": "ok"},
        {"role": "user", "content": "Thanks."},
        {"role": "assistant", "content": "Done."},
    ],
    "a named result": [
        TASK,
        {"role": "assistant", "content": "", "tool_calls": [call(1, "bash", {"command": "ls"})]},
        {"role": "tool", "name": "bash", "content": "a.txt"},
        {"role": "assistant", "content": "ok"},
    ],
    "rich arguments": [
        TASK,
        {"role": "assistant", "content": "", "tool_calls": [call(1, "bash", ARGUMENTS)]},
        {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": "done"},
        {"role": "assistant", "content": "ok"},
    ],
    "a reused call ID": [
        TASK,
        {"role": "assistant", "content": "", "tool_calls": [call(1, "bash", {"command": "ls"})]},
        {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": "a.txt"},
        {"role": "assistant", "content": "", "tool_calls": [call(1, "write", {"path": "x"})]},
        {"role": "tool", "tool_call_id": "c1", "name": "write", "content": "ok"},
        {"role": "assistant", "content": "Done."},
    ],
    "text in parts": [
        {
            "role": "user",
            "content": [{"type": "text", "text": "Part one."}, {"type": "text", "text": "Two."}],
        },
        {"role": "assistant", "content": "Two parts."},
    ],
    "reasoning without an answer": [
        TASK,
        {"role": "assistant", "content": "", "reasoning_content": "Thinking only."},
        {"role": "user", "content": "Well?"},
        {"role": "assistant", "content": "a.txt"},
    ],
}
EFFORTS = [None, "none", "low", "max", 0.5]


def template(tokenizer, messages, tools=TOOLS, effort=None):
    """The template's tokens and its generation mask, as vLLM tokenizes the prompt."""
    options = {} if effort is None else {"reasoning_effort": effort}
    out = tokenizer.apply_chat_template(
        messages,
        tools=list(tools) or None,
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
        **options,
    )
    return list(out["input_ids"]), [bool(flag) for flag in out["assistant_masks"]]


def renderer(tokenizer, effort=None):
    options = {} if effort is None else {"reasoning_effort": effort}
    return create_renderer(INKLING2_MODEL, tokenizer=tokenizer, chat_template_kwargs=options)


def assistant_turns(*, followed=False):
    """Each assistant message of each conversation, as ``(conversation, index)``.

    With ``followed``, only messages that more messages follow.
    """
    return [
        pytest.param(label, at, id=f"{label} @ {at}")
        for label, messages in CONVERSATIONS.items()
        for at, message in enumerate(messages)
        if message["role"] == "assistant" and (not followed or at + 1 < len(messages))
    ]


def bridge(built, prompt, reply, new, previous_messages):
    """Bridge as the client does, with the previous prompt's input."""
    return built.bridge(
        prompt,
        reply,
        new,
        TOOLS,
        previous_messages=previous_messages,
        previous_prompt_input=ModelInput.from_ints(list(prompt)),
    )


def sampled(tokenizer, messages, at, tools=TOOLS):
    """The prompt before assistant message ``at``, and the reply as the model writes it."""
    prompt, _ = template(tokenizer, messages[:at], tools)
    turn, _ = template(tokenizer, messages[: at + 1], tools)
    assert turn[: len(prompt)] == prompt
    return prompt, turn[len(prompt) :]


@pytest.mark.parametrize(
    "model",
    [
        "thinkingmachines/Inkling-2-Small",
        "thinkingmachines/Inkling-2-Small-MXFP8",
        "thinkingmachines/Inkling-2-Mini",
    ],
)
def test_each_inkling2_checkpoint_gets_the_cookbooks_renderer(inkling2_tokenizer, model):
    """The three checkpoints share one template and tokenizer, so one renderer serves them."""
    tokenizer = copy.copy(inkling2_tokenizer)
    tokenizer.name_or_path = model
    built = create_renderer(model, tokenizer=tokenizer)
    assert isinstance(built._renderer, Inkling2ImageRenderer)
    assert describe(built) == "Inkling2ImageRenderer"


@pytest.mark.parametrize("label", sorted(CONVERSATIONS))
@pytest.mark.parametrize("effort", EFFORTS, ids=str)
@pytest.mark.parametrize("tools", [TOOLS, []], ids=["tools", "no tools"])
def test_prompts_are_the_templates_tokens(inkling2_tokenizer, label, effort, tools):
    messages = CONVERSATIONS[label]
    rendered = renderer(inkling2_tokenizer, effort).render(messages, tools)
    assert list(rendered.ids) == template(inkling2_tokenizer, messages, tools, effort)[0]


@pytest.mark.parametrize("label", sorted(CONVERSATIONS))
def test_training_marks_exactly_the_templates_generated_tokens(inkling2_tokenizer, label):
    messages = CONVERSATIONS[label]
    conversation = renderer(inkling2_tokenizer).render_conversation(messages, TOOLS)
    ids, generated = template(inkling2_tokenizer, messages)
    assert list(conversation.ids) == ids
    assert list(conversation.generated) == generated


@pytest.mark.parametrize(("label", "at"), assistant_turns())
def test_a_sampled_turn_parses_to_its_message(inkling2_tokenizer, label, at):
    messages = CONVERSATIONS[label]
    message = messages[at]
    prompt, reply = sampled(inkling2_tokenizer, messages, at)
    parsed = renderer(inkling2_tokenizer).parse(prompt, reply, TOOLS)
    assert parsed.content == message["content"]
    assert parsed.reasoning_content == (message.get("reasoning_content") or None)
    expected = [
        (c["function"]["name"], c["function"]["arguments"]) for c in message.get("tool_calls") or []
    ]
    assert [(c.name, c.arguments) for c in parsed.tool_calls] == expected
    assert all(c.status.value == "ok" for c in parsed.tool_calls)


@pytest.mark.parametrize(("label", "at"), assistant_turns())
def test_a_parsed_turn_renders_back_to_the_template(inkling2_tokenizer, label, at):
    messages = CONVERSATIONS[label]
    prompt, reply = sampled(inkling2_tokenizer, messages, at)
    built = renderer(inkling2_tokenizer)
    native = copy.deepcopy(dict(built.parse(prompt, reply, TOOLS).native_message))
    # The gateway gives each call an ID, which the results name.
    for parsed_call, written in zip(
        native.get("tool_calls") or [], messages[at].get("tool_calls") or []
    ):
        parsed_call["id"] = written["id"]
    history = [*messages[:at], native, *messages[at + 1 :]]
    assert list(built.render(history, TOOLS).ids) == template(inkling2_tokenizer, messages)[0]


@pytest.mark.parametrize(("label", "at"), assistant_turns(followed=True))
def test_the_bridge_gives_the_templates_tokens(inkling2_tokenizer, label, at):
    """Tool results that name their tool bridge to the template's tokens."""
    messages = CONVERSATIONS[label]
    rest = messages[at + 1 :]
    new = rest[: next((k for k, m in enumerate(rest) if m["role"] == "assistant"), len(rest))]
    prompt, reply = sampled(inkling2_tokenizer, messages, at)
    bridged = bridge(renderer(inkling2_tokenizer), prompt, reply, new, messages[: at + 1])
    assert bridged is not None
    expected, _ = template(inkling2_tokenizer, messages[: at + 1 + len(new)])
    assert list(bridged.ids) == expected


@pytest.mark.parametrize("seed", range(300))
def test_random_arguments_parse_back_to_themselves(inkling2_tokenizer, seed):
    """The template writes arguments as JSON, so any JSON value comes back as it was."""
    arguments = random_arguments(random.Random(seed), ("<|",))
    messages = [
        {"role": "user", "content": "Act."},
        {"role": "assistant", "content": "", "tool_calls": [call(1, "act", arguments)]},
    ]
    prompt, reply = sampled(inkling2_tokenizer, messages, 1, ACT_TOOLS)
    parsed = renderer(inkling2_tokenizer).parse(prompt, reply, ACT_TOOLS)
    [result] = parsed.tool_calls
    assert result.status.value == "ok"
    assert same(result.arguments, arguments), (result.arguments, arguments)
    assert parsed.native_message is not None


def test_text_that_spells_a_control_token_stays_text(inkling2_tokenizer):
    """Caller text never becomes structure, unlike a served prompt.

    The template writes text as it is. vLLM then tokenizes ``<|end_message|>`` in a
    message as the control token, so a served Inkling 2 reads it as the message's end.
    Prime's renderer writes such text as ordinary tokens, so training sees only the
    structure the template writes. The prompt decodes to the same text either way.
    """
    marker = "<|end_message|>"
    messages = [
        {"role": "system", "content": f"Never write {marker}."},
        {"role": "user", "content": f"What is {marker}?"},
    ]
    plain = [{**m, "content": m["content"].replace(marker, "END")} for m in messages]
    built = renderer(inkling2_tokenizer)
    ids = list(built.render(messages, TOOLS).ids)
    want, _ = template(inkling2_tokenizer, messages)
    assert inkling2_tokenizer.decode(ids) == inkling2_tokenizer.decode(want)
    end = inkling2_tokenizer.convert_tokens_to_ids(marker)
    assert ids.count(end) == list(built.render(plain, TOOLS).ids).count(end)
    assert want.count(end) == ids.count(end) + 2


# --- images ---------------------------------------------------------------------------

PAD = "<|unused_200054|>"
SIZES = [(1, 1), (40, 40), (41, 40), (40, 41), (100, 50), (333, 217)]
WIDE = lettered_png((333, 217), label="W")
SMALL = lettered_png((41, 40), label="S")


def image(raw):
    return {"type": "image", "image": raw}


def widened(tokenizer, messages, images, tools=TOOLS, *, generation=False):
    """The template's tokens with each image's one pad widened to its patch count, as the
    inference engine widens them, and the generation mask widened alike."""
    out = tokenizer.apply_chat_template(
        messages,
        tools=list(tools) or None,
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
        add_generation_prompt=generation,
    )
    pad = tokenizer.convert_tokens_to_ids(PAD)
    counts = iter(image_tokens(*pil(raw).size) for raw in images)
    ids, mask = [], []
    for token, flag in zip(out["input_ids"], out["assistant_masks"], strict=True):
        times = next(counts) if token == pad else 1
        ids += [token] * times
        mask += [bool(flag)] * times
    assert next(counts, None) is None
    return ids, mask


def chunks(rendered):
    """Each image chunk's ``(expected_tokens, bytes)``, in prompt order."""
    model_input = getattr(rendered, "prompt_input", None) or rendered.model_input
    return [(c.expected_tokens, c.data) for c in model_input.chunks if c.type == "image"]


@pytest.mark.parametrize(
    ("size", "tokens"),
    [((1, 1), 1), ((40, 40), 1), ((41, 40), 2), ((40, 41), 2), ((100, 50), 6), ((80, 81), 6)],
)
def test_an_image_takes_one_token_per_40_pixel_patch(size, tokens):
    """The engine pads each side to whole 40-pixel patches and never resizes."""
    assert image_tokens(*size) == tokens


@pytest.mark.parametrize("size", SIZES, ids=str)
def test_an_image_prompt_is_the_templates_tokens_widened(inkling2_tokenizer, size):
    raw = lettered_png(size)
    messages = [{"role": "user", "content": [text("Look."), image(raw), text("What is it?")]}]
    rendered = renderer(inkling2_tokenizer).render(messages, TOOLS)
    expected, _ = widened(inkling2_tokenizer, messages, [raw], generation=True)
    assert list(rendered.ids) == expected
    assert chunks(rendered) == [(image_tokens(*size), raw)]


def test_images_in_user_and_tool_messages_keep_their_bytes_in_order(inkling2_tokenizer):
    messages = [
        {"role": "user", "content": [image(WIDE), text("Describe both.")]},
        {"role": "assistant", "content": "", "tool_calls": [call(1, "bash", {"command": "ls"})]},
        {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": [image(SMALL)]},
    ]
    rendered = renderer(inkling2_tokenizer).render(messages, TOOLS)
    expected, _ = widened(inkling2_tokenizer, messages, [WIDE, SMALL], generation=True)
    assert list(rendered.ids) == expected
    assert chunks(rendered) == [(image_tokens(333, 217), WIDE), (image_tokens(41, 40), SMALL)]


def test_training_marks_no_image_token_as_generated(inkling2_tokenizer):
    messages = [
        {"role": "user", "content": [image(WIDE), text("What letter?")]},
        {"role": "assistant", "content": "W", "reasoning_content": "It is a W."},
    ]
    conversation = renderer(inkling2_tokenizer).render_conversation(messages, TOOLS)
    ids, generated = widened(inkling2_tokenizer, messages, [WIDE])
    assert list(conversation.ids) == ids
    assert list(conversation.generated) == generated


def test_a_bridged_image_matches_a_full_render(inkling2_tokenizer):
    """A tool result with an image bridges after a prompt that already has one."""
    messages = [
        {"role": "user", "content": [image(WIDE), text("Look closer.")]},
        {"role": "assistant", "content": "", "tool_calls": [call(1, "bash", {"command": "zoom"})]},
        {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": [image(SMALL)]},
    ]
    built = renderer(inkling2_tokenizer)
    first = built.render(messages[:1], TOOLS)
    _, turn = sampled(inkling2_tokenizer, messages, 1)
    bridged = built.bridge(
        first.ids,
        tuple(turn),
        messages[2:],
        TOOLS,
        previous_messages=messages[:2],
        previous_prompt_input=first.prompt_input,
    )
    assert bridged is not None
    full = built.render(messages, TOOLS)
    assert bridged.ids == full.ids
    assert (
        chunks(bridged)
        == chunks(full)
        == [
            (image_tokens(333, 217), WIDE),
            (image_tokens(41, 40), SMALL),
        ]
    )


@pytest.mark.parametrize("role", ["system", "assistant"])
def test_an_image_outside_user_and_tool_messages_is_refused(inkling2_tokenizer, role):
    """The template takes images in user and tool messages only."""
    messages = [TASK, {"role": role, "content": [image(SMALL)]}]
    with pytest.raises(RenderingError):
        renderer(inkling2_tokenizer).render(messages, TOOLS)


@pytest.mark.parametrize(("label", "at"), assistant_turns(followed=True))
def test_tool_results_without_a_name_bridge_to_the_templates_tokens(inkling2_tokenizer, label, at):
    """The template names a result from the calls with its ID, and so does the bridge."""
    messages = CONVERSATIONS[label]
    rest = messages[at + 1 :]
    new = rest[: next((k for k, m in enumerate(rest) if m["role"] == "assistant"), len(rest))]
    nameless = [{k: v for k, v in m.items() if k != "name"} for m in new]
    prompt, reply = sampled(inkling2_tokenizer, messages, at)
    bridged = bridge(renderer(inkling2_tokenizer), prompt, reply, nameless, messages[: at + 1])
    assert bridged is not None
    expected, _ = template(inkling2_tokenizer, [*messages[: at + 1], *nameless])
    assert list(bridged.ids) == expected


def test_a_tool_result_whose_id_matches_no_call_renders_in_full(inkling2_tokenizer):
    """The template names such a result with no name, which only a full render writes."""
    messages = CONVERSATIONS["a tool cycle"]
    prompt, reply = sampled(inkling2_tokenizer, messages, 2)
    orphan = {"role": "tool", "tool_call_id": "unknown", "content": "a.txt"}
    built = renderer(inkling2_tokenizer)
    assert bridge(built, prompt, reply, [orphan], messages[:3]) is None
    expected, _ = template(inkling2_tokenizer, [*messages[:3], orphan])
    assert list(built.render([*messages[:3], orphan], TOOLS).ids) == expected


def test_a_turn_cut_off_at_the_token_limit_renders_in_full(inkling2_tokenizer):
    """The template has no close for a cut turn, so the bridge declines it."""
    messages = CONVERSATIONS["a tool cycle"]
    prompt, reply = sampled(inkling2_tokenizer, messages, 2)
    built = renderer(inkling2_tokenizer)
    cut = reply[: len(reply) // 2]
    assert bridge(built, prompt, cut, messages[3:4], messages[:3]) is None
    assert bridge(built, prompt, reply, messages[3:4], messages[:3]) is not None
    assert all(c.status.value != "ok" for c in built.parse(prompt, cut, TOOLS).tool_calls)


def test_a_reply_that_writes_an_image_marker_still_bridges(inkling2_tokenizer):
    """Only images the prompt sent count as earlier images, not tokens the model wrote."""
    messages = [
        {"role": "user", "content": [image(WIDE), text("Look closer.")]},
        {"role": "assistant", "content": "", "tool_calls": [call(1, "bash", {"command": "ls"})]},
        {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": "a.txt"},
        {"role": "assistant", "content": "", "tool_calls": [call(2, "bash", {"command": "zoom"})]},
        {"role": "tool", "tool_call_id": "c2", "name": "bash", "content": [image(SMALL)]},
    ]
    built = renderer(inkling2_tokenizer)
    first = built.render(messages[:1], TOOLS)
    _, turn = sampled(inkling2_tokenizer, messages, 1)
    marker = inkling2_tokenizer.convert_tokens_to_ids(["<|content_image|>", PAD])
    reply = (*marker, *turn)
    second = built.bridge(
        first.ids,
        reply,
        messages[2:3],
        TOOLS,
        previous_messages=messages[:2],
        previous_prompt_input=first.prompt_input,
    )
    assert second is not None
    _, turn = sampled(inkling2_tokenizer, messages, 3)
    third = built.bridge(
        second.ids,
        tuple(turn),
        messages[4:],
        TOOLS,
        previous_messages=messages[:4],
        previous_prompt_input=second.prompt_input,
    )
    assert third is not None
    assert third.ids[: len(second.ids) + len(turn)] == (*second.ids, *turn)
    assert chunks(third) == [(image_tokens(333, 217), WIDE), (image_tokens(41, 40), SMALL)]


@pytest.mark.parametrize("method", ["render", "render_conversation"])
def test_an_untyped_image_part_renders_as_a_typed_one(inkling2_tokenizer, method):
    """An image part without a type is still an image, as every renderer reads it."""

    def conversation(part):
        return [
            {"role": "user", "content": [part, text("What letter?")]},
            {"role": "assistant", "content": "W"},
        ]

    built = renderer(inkling2_tokenizer)
    typed = getattr(built, method)(conversation(image(WIDE)), TOOLS)
    untyped = getattr(built, method)(conversation({"image": WIDE}), TOOLS)
    assert untyped.ids == typed.ids
    assert chunks(untyped) == chunks(typed) == [(image_tokens(333, 217), WIDE)]


@pytest.mark.parametrize(
    "options",
    [
        {"reasoning_effort": 1.0},
        {"reasoning_effort": True},
        {"reasoning_effort": -0.1},
        {"reasoning_effort": "extreme"},
        {"enable_thinking": True},
    ],
    ids=["above 0.99", "a boolean", "below 0", "an unknown name", "an unknown option"],
)
def test_a_template_option_the_template_refuses_is_refused_when_built(inkling2_tokenizer, options):
    with pytest.raises(ValueError):
        create_renderer(INKLING2_MODEL, tokenizer=inkling2_tokenizer, chat_template_kwargs=options)


@pytest.mark.parametrize(
    "part",
    [{"output": "a.txt"}, {"type": "text", "output": "a.txt"}],
    ids=["untyped", "typed text"],
)
def test_a_text_part_without_text_is_refused_not_dropped(inkling2_tokenizer, part):
    """The template writes such a part as empty text, so its content would be lost."""
    messages = copy.deepcopy(CONVERSATIONS["a tool cycle"])
    messages[3]["content"] = [part]
    with pytest.raises(RenderingError):
        renderer(inkling2_tokenizer).render(messages, TOOLS)


def test_a_conversation_the_template_refuses_is_a_rendering_error(inkling2_tokenizer):
    """The template's own refusals reach the caller as a RenderingError."""
    messages = copy.deepcopy(CONVERSATIONS["a tool cycle"])
    messages[2]["name"] = "write"  # The template requires the name of its call, bash.
    with pytest.raises(RenderingError):
        renderer(inkling2_tokenizer).render(messages, TOOLS)
