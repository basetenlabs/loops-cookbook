"""The Kimi K3.1 Pro renderer against the model's own encoder and tokenizer.

Kimi K3.1 Pro has no Jinja template. ``apply_chat_template`` runs ``encoding_k3.py`` from
the model's repository, which encodes control tokens and text separately. Every expected
token sequence here comes from that call with ``tokenize=True``, never from decoded
text, because text that quotes a control token decodes to the same string.

The ``kimi_tokenizer`` fixture in ``conftest.py`` says where the tokenizer comes from.
"""

import random
import re

import pytest

from loops_cookbook.llm.factory import create_renderer, describe
from loops_cookbook.llm.rendering import RenderingError, UnsupportedContextError

from .conftest import KIMI_MODEL as MODEL

MARKERS = re.compile(r"(<\|open\|>|<\|close\|>|<\|sep\|>|<\|end_of_msg\|>)")
BASH = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Run a command.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "integer", "minimum": 1},
            },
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
OPTIONS = {
    "the default": {},
    "thinking off": {"thinking": False},
    "low effort": {"thinking_effort": "low"},
    "no effort note": {"thinking_effort": None},
}


@pytest.fixture(scope="module")
def tokenizer(kimi_tokenizer):
    return kimi_tokenizer


def call(n, name, arguments):
    return {"id": f"c{n}", "type": "function", "function": {"name": name, "arguments": arguments}}


def tool(n, content):
    """A tool result as the gateway sends it, by ``tool_call_id`` and with no ``name``."""
    return {"role": "tool", "tool_call_id": f"c{n}", "content": content}


SYSTEM = {"role": "system", "content": 'You review "contracts" & leases.'}
TASK = {"role": "user", "content": "Summarise the lease. Quote <|open|> if you see it."}
CONVERSATIONS = {
    "a tool cycle": [
        SYSTEM,
        TASK,
        {
            "role": "assistant",
            "content": "Listing.",
            "reasoning_content": "List the files.\n",
            "tool_calls": [call(1, "bash", {"command": "ls -la\n  <|sep|>", "timeout": 30})],
        },
        tool(1, "a.docx <|end_of_msg|>"),
    ],
    "two calls answered out of order": [
        SYSTEM,
        TASK,
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Look, then write.",
            "tool_calls": [
                call(1, "bash", {"command": "ls"}),
                call(2, "write", {"path": 'a "b".md', "content": "line\n  30\n"}),
            ],
        },
        tool(2, "ok"),
        tool(1, "a"),
    ],
    "after a final answer, another task": [
        TASK,
        {"role": "assistant", "content": "Done.", "reasoning_content": "Easy."},
        {"role": "user", "content": "Résumé — 合同 ✓", "name": "reviewer"},
    ],
    "a turn without reasoning, then new tools": [
        TASK,
        {"role": "assistant", "content": [{"type": "text", "text": "No reasoning."}]},
        {"role": "system", "tools": [WRITE]},
        {"role": "user", "content": [{"type": "text", "text": "Now write it."}]},
    ],
}


def reference(tokenizer, messages, options, *, generation=True, tools=TOOLS):
    """The encoder's own tokens for ``messages``."""
    return list(
        tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=True, add_generation_prompt=generation, **options
        )
    )


def extension(tokenizer, options):
    return create_renderer(MODEL, tokenizer=tokenizer, chat_template_kwargs=options)


def first_turn(tokenizer, messages, options):
    """The first assistant turn's index, the prompt before it, and its reply as sampled."""
    at = next(i for i, m in enumerate(messages) if m["role"] == "assistant")
    prompt = reference(tokenizer, messages[:at], options)
    history = reference(tokenizer, messages[: at + 1], options, generation=False)
    assert history[: len(prompt)] == prompt
    return at, prompt, history[len(prompt) :]


def sampled(tokenizer, text):
    """Tokens as the model samples ``text``: its markers as control tokens, the rest as text."""
    ids = []
    for piece in MARKERS.split(text):
        if piece:
            ids += tokenizer.encode(piece, allow_special_tokens=bool(MARKERS.fullmatch(piece)))
    return ids


@pytest.mark.parametrize("options", sorted(OPTIONS))
@pytest.mark.parametrize("label", sorted(CONVERSATIONS))
def test_prompts_and_histories_are_the_encoders_tokens(tokenizer, label, options):
    messages, kwargs = CONVERSATIONS[label], OPTIONS[options]
    built = extension(tokenizer, kwargs)
    assert list(built.render(messages, TOOLS).ids) == reference(tokenizer, messages, kwargs)
    assert list(built.render(messages, []).ids) == reference(tokenizer, messages, kwargs, tools=[])
    history = built.render_conversation(messages, TOOLS)
    assert list(history.ids) == reference(tokenizer, messages, kwargs, generation=False)


@pytest.mark.parametrize("options", sorted(OPTIONS))
@pytest.mark.parametrize("label", sorted(CONVERSATIONS))
def test_the_generated_tokens_are_the_sampled_reply(tokenizer, label, options):
    """Supervised training trains on exactly what the model would sample for each turn."""
    messages, kwargs = CONVERSATIONS[label], OPTIONS[options]
    at, _, reply = first_turn(tokenizer, messages, kwargs)
    history = extension(tokenizer, kwargs).render_conversation(messages, TOOLS)
    generated = [
        token
        for token, owner, flag in zip(history.ids, history.owners, history.generated, strict=True)
        if flag
    ]
    assert generated == reply
    assert all(owner == at for owner, flag in zip(history.owners, history.generated) if flag)


@pytest.mark.parametrize("options", sorted(OPTIONS))
@pytest.mark.parametrize("label", sorted(CONVERSATIONS))
def test_the_bridge_gives_the_encoders_tokens(tokenizer, label, options):
    messages, kwargs = CONVERSATIONS[label], OPTIONS[options]
    at, prompt, reply = first_turn(tokenizer, messages, kwargs)
    bridged = extension(tokenizer, kwargs).bridge(
        prompt, reply, messages[at + 1 :], TOOLS, previous_messages=messages[: at + 1]
    )
    assert bridged is not None
    assert list(bridged.ids) == reference(tokenizer, messages, kwargs)


@pytest.mark.parametrize("options", sorted(OPTIONS))
@pytest.mark.parametrize("label", sorted(CONVERSATIONS))
def test_a_reply_parses_back_to_its_message(tokenizer, label, options):
    """The parsed turn, appended to history, renders back to the tokens the model wrote."""
    messages, kwargs = CONVERSATIONS[label], OPTIONS[options]
    at, prompt, reply = first_turn(tokenizer, messages, kwargs)
    turn = messages[at]
    parsed = extension(tokenizer, kwargs).parse(prompt, reply, TOOLS)
    content = turn["content"]
    if isinstance(content, list):
        content = "".join(part["text"] for part in content)
    thinking = kwargs.get("thinking", True)
    assert parsed.content == content
    assert parsed.reasoning_content == (
        (turn.get("reasoning_content") or None) if thinking else None
    )
    assert [(c.name, c.arguments, c.status.value) for c in parsed.tool_calls] == [
        (c["function"]["name"], c["function"]["arguments"], "ok")
        for c in turn.get("tool_calls", [])
    ]
    assert parsed.native_message is not None
    # The format writes no call IDs. The agent's history gives each call its own, as the
    # gateway does, and the encoder orders the results by them.
    native = {**parsed.native_message}
    if "tool_calls" in native:
        native["tool_calls"] = [
            {**written, "id": original["id"]}
            for written, original in zip(native["tool_calls"], turn["tool_calls"], strict=True)
        ]
    rendered = extension(tokenizer, kwargs).render(
        [*messages[:at], native, *messages[at + 1 :]], TOOLS
    )
    assert list(rendered.ids) == reference(tokenizer, messages, kwargs)


def test_json_text_arguments_keep_their_spelling(tokenizer):
    """The encoder writes each value of an arguments string as it was spelled."""
    arguments = '{"command": "ls", "timeout": 1e2, "extra": [1,2] } trailing'
    messages = [
        TASK,
        {"role": "assistant", "content": "", "tool_calls": [call(1, "bash", arguments)]},
    ]
    built = extension(tokenizer, {})
    expected = reference(tokenizer, messages, {}, generation=False)
    assert list(built.render_conversation(messages, TOOLS).ids) == expected
    for not_an_object in ("[1, 2]", "  ", "{bad json"):
        messages[1]["tool_calls"][0]["function"]["arguments"] = not_an_object
        expected = reference(tokenizer, messages, {}, generation=False)
        assert list(built.render_conversation(messages, TOOLS).ids) == expected


CALL = '<|open|>call tool="{name}" index="1"<|sep|>{body}<|close|>call<|sep|>'


def argument(key, value, kind="string"):
    return f'<|open|>argument key="{key}" type="{kind}"<|sep|>{value}<|close|>argument<|sep|>'


def reply_with(body, name="bash", end="<|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>"):
    return (
        "plan<|close|>think<|sep|><|open|>response<|sep|><|close|>response<|sep|>"
        "<|open|>tools<|sep|>" + CALL.format(name=name, body=body) + end
    )


def parse(tokenizer, text, tools=TOOLS):
    prompt = reference(tokenizer, [TASK], {})
    return extension(tokenizer, {}).parse(prompt, sampled(tokenizer, text), tools)


def test_arguments_are_read_by_the_type_the_model_wrote(tokenizer):
    body = (
        argument("command", "  cat a.py\n")
        + argument("timeout", "30", "number")
        + argument("flags", '["-v", "-n"]', "array")
        + argument("note", "thirty", "number")
    )
    [read] = parse(tokenizer, reply_with(body)).tool_calls
    assert read.status.value == "ok"
    # A string keeps its whitespace; a typed value that is not JSON reaches the tool as text.
    assert read.arguments == {
        "command": "  cat a.py\n",
        "timeout": 30,
        "flags": ["-v", "-n"],
        "note": "thirty",
    }


def test_a_value_may_quote_the_markup_as_text(tokenizer):
    """Only control tokens close a tag, so text that spells one is part of the value."""
    quoted = "grep '<|close|>argument<|sep|>' a.txt"
    ids = sampled(tokenizer, reply_with("@@"))
    at = ids.index(tokenizer.encode("@@", allow_special_tokens=False)[0])
    ids[at : at + 1] = sampled(tokenizer, argument("command", "@@"))
    value = ids.index(tokenizer.encode("@@", allow_special_tokens=False)[0])
    ids[value : value + 1] = tokenizer.encode(quoted, allow_special_tokens=False)
    prompt = reference(tokenizer, [TASK], {})
    [read] = extension(tokenizer, {}).parse(prompt, ids, TOOLS).tool_calls
    assert (read.status.value, read.arguments) == ("ok", {"command": quoted})


def test_a_json_block_holds_the_whole_arguments(tokenizer):
    block = '<|open|>json type="object"<|sep|>{"command": "ls"}<|close|>json<|sep|>'
    [read] = parse(tokenizer, reply_with(block)).tool_calls
    assert (read.status.value, read.arguments) == ("ok", {"command": "ls"})
    not_an_object = '<|open|>json type="object"<|sep|>[1, 2]<|close|>json<|sep|>'
    parsed = parse(tokenizer, reply_with(not_an_object))
    assert parsed.tool_calls[0].status.value == "invalid_json"
    assert parsed.native_message is None


def test_an_undeclared_tool_keeps_its_message(tokenizer):
    parsed = parse(tokenizer, reply_with(argument("command", "ls"), name="bsah"))
    [read] = parsed.tool_calls
    assert (read.name, read.status.value) == ("bsah", "unknown_tool")
    assert parsed.native_message["tool_calls"][0]["function"] == {
        "name": "bsah",
        "arguments": {"command": "ls"},
    }


@pytest.mark.parametrize(
    ("body", "status"),
    [
        (argument("command", "ls") + "and more", "malformed_structure"),
        (argument("command", "ls") + argument("command", "rm"), "malformed_structure"),
        (argument("command", "ls<|open|>x<|sep|>"), "malformed_structure"),
        ('<|open|>argument key="command"<|sep|>ls<|close|>json<|sep|>', "malformed_structure"),
        (
            '<|open|>json type="object"<|sep|>{}<|close|>json<|sep|>' + argument("a", "b"),
            "malformed_structure",
        ),
        ('<|open|>argument key="command"<|sep|>', "malformed_structure"),
        ('<|open|>argument key="command"<|sep|>ls', "malformed_structure"),
    ],
    ids=["stray text", "a repeated key", "a control token in a value", "a mismatched close",
         "a json block and an argument", "an argument never opened its value",
         "an argument never closed"],
)  # fmt: skip
def test_a_call_that_is_not_one_well_formed_block_is_reported(tokenizer, body, status):
    parsed = parse(tokenizer, reply_with(body))
    assert [c.status.value for c in parsed.tool_calls] == [status]
    assert parsed.native_message is None


def test_a_nameless_or_cut_off_call_is_reported(tokenizer):
    [nameless] = parse(tokenizer, reply_with(argument("command", "ls"), name="")).tool_calls
    assert nameless.status.value == "missing_name"
    cut = reply_with(argument("command", "ls"), end="")[: -len("<|close|>call<|sep|>")]
    [unclosed] = parse(tokenizer, cut).tool_calls
    assert unclosed.status.value == "unclosed_block"


def test_a_channel_left_open_ends_at_the_messages_close(tokenizer):
    """A model that skips a channel's close still ends its message; nothing is lost."""
    unclosed_response = (
        "plan<|close|>think<|sep|><|open|>response<|sep|>Done.<|close|>message<|sep|>"
    )
    assert parse(tokenizer, unclosed_response).content == "Done."
    open_tools = reply_with(argument("command", "ls"), end="<|close|>message<|sep|>")
    [read] = parse(tokenizer, open_tools).tool_calls
    assert (read.status.value, read.arguments) == ("ok", {"command": "ls"})
    open_call = reply_with(argument("command", "ls"))
    open_call = open_call.replace("<|close|>call<|sep|>", "")
    [broken] = parse(tokenizer, open_call).tool_calls
    assert broken.status.value == "malformed_structure"


def test_nothing_after_the_messages_close_is_read(tokenizer):
    """Generation stops only at ``<|end_of_msg|>``, so tokens may follow the message's close."""
    trailing = "<|open|>response<|sep|>late<|close|>response<|sep|><|open|>tools<|sep|>"
    trailing += (
        CALL.format(name="bash", body=argument("command", "rm -rf /")) + "<|close|>tools<|sep|>"
    )
    closed_in_think = "plan<|close|>message<|sep|>more<|close|>think<|sep|>" + trailing
    parsed = parse(tokenizer, closed_in_think)
    assert (parsed.reasoning_content, parsed.reasoning_complete) == ("plan", True)
    assert (parsed.content, parsed.tool_calls) == ("", ())
    after_response = "plan<|close|>think<|sep|><|open|>response<|sep|>Done.<|close|>response<|sep|>"
    parsed = parse(tokenizer, after_response + "<|close|>message<|sep|>" + trailing)
    assert (parsed.content, parsed.tool_calls) == ("Done.", ())


def test_reasoning_cut_off_is_reported_open(tokenizer):
    parsed = parse(tokenizer, "Let me think <|open|>tools<|sep|>")
    assert parsed.reasoning_complete is False
    assert (parsed.content, parsed.tool_calls) == ("", ())


def test_a_turn_cut_off_at_the_token_limit_is_closed_and_bridged(tokenizer):
    """Its call did not parse, so the next turn can only extend its sampled tokens."""
    prompt = reference(tokenizer, [TASK], {})
    cut = sampled(tokenizer, reply_with(argument("command", "cat > a"), end=""))[:-5]
    built = extension(tokenizer, {})
    result = {"role": "tool", "tool_call_id": "x", "name": "bash", "content": "error"}
    bridged = built.bridge(
        prompt, cut, [result], TOOLS, previous_messages=[TASK, {"role": "assistant", "content": ""}]
    )
    end = tokenizer.encode("<|end_of_msg|>", allow_special_tokens=True)
    after = reference(tokenizer, [TASK, {"role": "assistant", "content": ""}, result], {})
    tail = after[
        len(
            reference(tokenizer, [TASK, {"role": "assistant", "content": ""}], {}, generation=False)
        ) :
    ]
    assert list(bridged.ids) == [*prompt, *cut, *end, *tail]


def test_a_result_without_a_name_or_id_is_named_by_the_sampled_call(tokenizer):
    """The encoder names such a result by its call's position, as the bridge does."""
    messages = [
        TASK,
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
            "name": "write", "arguments": {"path": "a"}}}]},
        {"role": "tool", "content": "ok"},
    ]  # fmt: skip
    _, prompt, reply = first_turn(tokenizer, messages, {})
    bridged = extension(tokenizer, {}).bridge(
        prompt, reply, messages[2:], TOOLS, previous_messages=[TASK, {"role": "assistant"}]
    )
    assert list(bridged.ids) == reference(tokenizer, messages, {})


@pytest.mark.parametrize("seed", range(100))
def test_random_calls_parse_back_to_themselves(tokenizer, seed):
    """Arguments of every schema shape, written by the encoder, read back with their types."""
    from .test_tool_argument_round_trip import TOOLS as SHAPES
    from .test_tool_argument_round_trip import random_arguments, same

    arguments = random_arguments(random.Random(seed), ())
    messages = [
        TASK,
        {"role": "assistant", "content": "", "tool_calls": [call(1, "act", arguments)]},
        tool(1, "ok"),
    ]
    _, prompt, reply = first_turn(tokenizer, messages, {})
    parsed = extension(tokenizer, {}).parse(prompt, reply, SHAPES)
    [read] = parsed.tool_calls
    assert read.status.value == "ok"
    assert same(read.arguments, arguments), (read.arguments, arguments)
    rendered = extension(tokenizer, {}).render([TASK, parsed.native_message, tool(1, "ok")], SHAPES)
    assert list(rendered.ids) == reference(tokenizer, messages, {}, tools=SHAPES)


def test_the_cookbook_renderer_is_selected_and_refuses_what_it_cannot_render(tokenizer):
    built = extension(tokenizer, {})
    assert describe(built) == "KimiK3Renderer"
    assert built.stop_sequences == tuple(
        tokenizer.encode("<|end_of_msg|>", allow_special_tokens=True)
    )
    with pytest.raises(ValueError, match="reasoning_effort"):
        extension(tokenizer, {"reasoning_effort": "low"})
    image = {"role": "user", "content": [{"type": "image", "image": b"\x89PNG"}]}
    with pytest.raises(UnsupportedContextError):
        built.render([image], TOOLS)
    with pytest.raises(RenderingError):
        built.render([{"role": "developer", "content": "x"}], TOOLS)


def test_prime_still_has_no_kimi_k3_renderer():
    """When Prime maps Kimi K3.1 Pro to a renderer of its own, compare it with this one.

    If Prime's matches the encoder, remove this extension and its entry in
    ``COOKBOOK_RENDERERS``, as renderer_extensions/README.md describes.
    """
    from renderers.base import MODEL_RENDERER_MAP

    assert not any("kimi-k3" in name.casefold() for name in MODEL_RENDERER_MAP)
