"""A reply's reasoning tokens, counted on its sampled tokens by the real renderers."""

import pytest

from loops_cookbook.llm.factory import create_renderer

HISTORY = [{"role": "user", "content": "List the files."}]
REASONING = "The user wants the files listed, so I will run ls in the working directory."
GLM53 = "loops_cookbook.llm.renderer_extensions.glm53:renderer"


def _sampled(tool_call_model, text):
    tokenizer, renderer, _ = tool_call_model
    prompt = renderer.render(HISTORY)
    completion = tokenizer.encode(text, add_special_tokens=False)
    return renderer, completion, renderer.parse(prompt.ids, completion, [])


def test_reasoning_is_the_tokens_before_it_closed(tool_call_model):
    tokenizer, _, close = tool_call_model
    if not close:
        pytest.skip("this model's options turn reasoning off")
    renderer, completion, parsed = _sampled(tool_call_model, REASONING + close + "Done.<|im_end|>")
    expected = len(tokenizer.encode(REASONING, add_special_tokens=False))
    assert renderer.reasoning_tokens(completion, parsed) == expected < len(completion)


@pytest.mark.parametrize("closed", [True, False], ids=["closed", "cut"])
def test_glm_reasoning_is_the_tokens_before_it_closed(glm_tokenizer, closed):
    renderer = create_renderer("zai-org/GLM-5.3", renderer=GLM53, tokenizer=glm_tokenizer)
    prompt = renderer.render(HISTORY)
    rest = "</think>Done." if closed else ""
    completion = glm_tokenizer.encode(REASONING + rest, add_special_tokens=False)
    parsed = renderer.parse(prompt.ids, completion, [])
    expected = len(glm_tokenizer.encode(REASONING, add_special_tokens=False))
    assert renderer.reasoning_tokens(completion, parsed) == expected


def test_a_reply_cut_while_reasoning_is_all_reasoning(tool_call_model):
    if not tool_call_model[2]:
        pytest.skip("this model's options turn reasoning off")
    renderer, completion, parsed = _sampled(tool_call_model, REASONING)
    assert renderer.reasoning_tokens(completion, parsed) == len(completion)


@pytest.mark.parametrize("answer", ["Done.", "The delimiter is </think>."])
def test_a_reply_without_reasoning_has_none(tool_call_model, answer):
    """With reasoning off, a ``</think>`` the model writes is part of its answer."""
    renderer, completion, parsed = _sampled(
        tool_call_model, tool_call_model[2] + answer + "<|im_end|>"
    )
    assert renderer.reasoning_tokens(completion, parsed) == 0


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (REASONING + "<|close|>think<|sep|><|open|>response<|sep|>Done.", "reasoning"),
        (REASONING, "all"),
        ("<|close|>think<|sep|><|open|>response<|sep|>Done.", 0),
    ],
    ids=["closed", "cut", "none"],
)
def test_kimi_reasoning_is_the_tokens_before_its_channel_closed(kimi_tokenizer, reply, expected):
    """Kimi's reasoning closes on three tokens, <|close|>, think and <|sep|>."""
    renderer = create_renderer(kimi_tokenizer.name_or_path, tokenizer=kimi_tokenizer)
    prompt = renderer.render(HISTORY)
    completion = kimi_tokenizer.encode(
        reply + "<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>"
        if expected != "all"
        else reply,
        add_special_tokens=False,
    )
    parsed = renderer.parse(prompt.ids, completion, [])
    counts = {
        "reasoning": len(kimi_tokenizer.encode(REASONING, add_special_tokens=False)),
        "all": len(completion),
    }
    assert renderer.reasoning_tokens(completion, parsed) == counts.get(expected, expected)


@pytest.mark.parametrize("tag", ["think", "message"])
def test_kimi_reasoning_ends_at_a_close_however_its_name_was_tokenized(kimi_tokenizer, tag):
    """The model may spell a tag's name in other tokens; the parser and the count agree.

    A message closed while ``think`` is still open ends the reasoning there too.
    """
    renderer = create_renderer(kimi_tokenizer.name_or_path, tokenizer=kimi_tokenizer)
    prompt = renderer.render(HISTORY)

    def control(token):
        [token_id] = kimi_tokenizer.encode(token, allow_special_tokens=True)
        return token_id

    def text(piece):
        return list(kimi_tokenizer.encode(piece, allow_special_tokens=False))

    split = text(tag[:2]) + text(tag[2:])
    assert split != text(tag)
    reasoning = text(REASONING)
    completion = [*reasoning, control("<|close|>"), *split, control("<|sep|>")]
    if tag == "think":
        completion += [control("<|open|>"), *text("response"), control("<|sep|>"), *text("Done.")]
        completion += [control("<|close|>"), *text("response"), control("<|sep|>")]
        completion += [control("<|close|>"), *text("message"), control("<|sep|>")]
    completion.append(control("<|end_of_msg|>"))
    parsed = renderer.parse(prompt.ids, completion, [])
    assert (parsed.reasoning_content, parsed.reasoning_complete) == (REASONING, True)
    assert renderer.reasoning_tokens(completion, parsed) == len(reasoning)


@pytest.mark.parametrize(
    ("thinking", "reply", "expected"),
    [
        (True, REASONING + "</think>Done.<｜end▁of▁sentence｜>", "reasoning"),
        (True, REASONING, "all"),
        (False, "Done.<｜end▁of▁sentence｜>", 0),
        (False, "The delimiter is </think>.<｜end▁of▁sentence｜>", 0),
    ],
    ids=["closed", "cut", "none", "a written </think>"],
)
def test_deepseek_reasoning_is_the_tokens_before_it_closed(deepseek_v41, thinking, reply, expected):
    """With thinking off, the prompt closes the reasoning, so a written ``</think>`` is text."""
    _, tokenizer, _ = deepseek_v41
    renderer = create_renderer(
        tokenizer.name_or_path,
        tokenizer=tokenizer,
        chat_template_kwargs={"enable_thinking": thinking},
    )
    prompt = renderer.render(HISTORY)
    completion = tokenizer.encode(reply, add_special_tokens=False)
    parsed = renderer.parse(prompt.ids, completion, [])
    counts = {
        "reasoning": len(tokenizer.encode(REASONING, add_special_tokens=False)),
        "all": len(completion),
    }
    assert renderer.reasoning_tokens(completion, parsed) == counts.get(expected, expected)
