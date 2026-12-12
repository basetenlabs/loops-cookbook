"""Six multimodal models the cookbook runs, held to the same image contract.

Each model is checked against a reference the cookbook does not write. Where the
checkpoint's own processor loads, the reference is the processor expanding the chat
template's text. Otherwise it is the template's tokens with each image's one
placeholder widened to the count the inference engine gives it.

For every model, a prompt with images is the reference's tokens. Each image chunk
carries its own image's bytes and token count, in order. Training never marks an image
token as generated. A tool result with an image bridges onto the sampled tokens and
keeps the earlier images. An image in an assistant message is refused.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import pytest
from baseten.loops.models import ImageChunk
from support.images import lettered_png, pil

from loops_cookbook.llm.factory import create_renderer
from loops_cookbook.llm.images import image_placeholders
from loops_cookbook.llm.rendering import RenderingError

from .conftest import (
    DEEPSEEK_V41_MODELS,
    GLM_MODELS,
    INKLING2_MODEL,
    INKLING2_REVISION,
    NEMOTRON_SUPER_VL,
    NEMOTRON_SUPER_VL_REVISIONS,
    QWEN4_MODEL,
    QWEN4_REVISION,
    VLM_CONTRACT_MODELS,
    pinned_snapshot,
    pinned_tokenizer,
)

# Sizes that fit no model's patch grid, so each model pads or resizes them.
WIDE = lettered_png((333, 217), label="W")
TALL = lettered_png((48, 300), label="T")
SMALL = lettered_png((41, 40), label="S")

LOOK = {
    "type": "function",
    "function": {
        "name": "look",
        "description": "Look at a file.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}
TOOLS = [LOOK]


def text(body):
    return {"type": "text", "text": body}


def image(raw):
    return {"type": "image", "image": raw}


def user(*parts):
    return {"role": "user", "content": list(parts)}


CALL = {
    "role": "assistant",
    "content": "",
    "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "look", "arguments": {"path": "a"}}}
    ],
}
ANSWER = {"role": "assistant", "content": "It is a letter."}


def result(*parts):
    return {"role": "tool", "tool_call_id": "c1", "name": "look", "content": list(parts)}


CONVERSATIONS = {
    "one image": [user(text("What letter is this?"), image(WIDE))],
    "two images in one message": [user(image(TALL), text("Compare them."), image(SMALL))],
    "an image in a tool result": [
        user(text("Look at file a.")),
        CALL,
        result(image(WIDE), text("This is a.")),
    ],
    "images in two tasks": [
        user(image(SMALL), text("What letter?")),
        ANSWER,
        user(text("And this one?"), image(TALL)),
    ],
}


def images_of(messages) -> list[bytes]:
    """The image bytes in history order, which is the order every template writes them."""
    return [
        part["image"]
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image"
    ]


def as_pil(messages):
    """The same messages with image bytes as PIL images, as Hugging Face processors want."""
    out = deepcopy(messages)
    for message in out:
        if isinstance(message.get("content"), list):
            message["content"] = [
                {**part, "image": pil(part["image"])} if part.get("type") == "image" else part
                for part in message["content"]
            ]
    return out


# --- the models ------------------------------------------------------------------------


@dataclass(frozen=True)
class Model:
    name: str
    revision: str
    cache: str
    pad: str
    """The placeholder token each image's run is made of."""
    reference: Callable[[Any, Any, list, Sequence], list[int]]
    """``reference(tokenizer, processor, messages, tools)``: the tokens to match."""
    processor: str | None = None
    """``auto`` for the checkpoint's processor, ``image`` for its image processor alone."""
    remote_code: bool = False


def by_processor(tokenizer, processor, messages, tools):
    """The template's text, expanded by the checkpoint's own processor."""
    text_ = processor.apply_chat_template(
        as_pil(messages), tools=list(tools) or None, tokenize=False, add_generation_prompt=True
    )
    images = [pil(raw) for raw in images_of(messages)]
    # No tensors: some processors cannot stack images of different sizes.
    return [int(token) for token in processor(text=[text_], images=images)["input_ids"][0]]


def widened(count: Callable[[Any, bytes], int]):
    """The template's tokens with each image's one pad widened to ``count(processor, raw)``."""

    def reference(tokenizer, processor, messages, tools, *, pad):
        text_ = tokenizer.apply_chat_template(
            deepcopy(messages),
            tools=list(tools) or None,
            tokenize=False,
            add_generation_prompt=True,
        )
        pad_id = tokenizer.convert_tokens_to_ids(pad)
        counts = iter(count(processor, raw) for raw in images_of(messages))
        ids = []
        for token in tokenizer.encode(text_, add_special_tokens=False):
            ids += [token] * next(counts) if token == pad_id else [token]
        assert next(counts, None) is None, "the template wrote fewer pads than images"
        return ids

    return reference


def qwen_vision_tokens(processor, raw):
    grid = processor(images=[pil(raw)], return_tensors="np")["image_grid_thw"][0]
    return int(grid.prod()) // processor.merge_size**2


def pinned(counts: dict[tuple[int, int], int]) -> Callable[[Any, bytes], int]:
    """Read each image's count from a table worked out outside the cookbook."""
    return lambda _, raw: counts[pil(raw).size]


DEEPSEEK_TOKENS = {(333, 217): 200, (48, 300): 233, (41, 40): 197}
"""The trainer's ``deepseek_v41_image_tokens`` on the checkpoint's ``vision_config``."""

INKLING2_TOKENS = {(333, 217): 9 * 6, (48, 300): 2 * 8, (41, 40): 2 * 1}
"""vLLM's Inkling 2 processor: one token per 40-pixel patch, each side rounded up."""


QWEN38 = "Qwen/Qwen3.8-27B"
DEEPSEEK = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
MODELS = {
    model.name: model
    for model in [
        Model(
            "zai-org/GLM-5.3-Flash",
            GLM_MODELS["GLM-5.3-Flash"],
            "LOOPS_GLM_TOKENIZER_CACHE",
            "<|image|>",
            by_processor,
            processor="auto",
        ),
        Model(
            NEMOTRON_SUPER_VL,
            NEMOTRON_SUPER_VL_REVISIONS[NEMOTRON_SUPER_VL],
            "LOOPS_NEMOTRON_TOKENIZER_CACHE",
            "<image>",
            by_processor,
            processor="auto",
            remote_code=True,
        ),
        Model(
            QWEN38,
            VLM_CONTRACT_MODELS[QWEN38],
            "LOOPS_QWEN_TOKENIZER_CACHE",
            "<|image_pad|>",
            by_processor,
            processor="auto",
        ),
        # Qwen4's processor is code that needs xgrammar, so its image processor counts.
        Model(
            QWEN4_MODEL,
            QWEN4_REVISION,
            "LOOPS_QWEN_TOKENIZER_CACHE",
            "<|image_pad|>",
            widened(qwen_vision_tokens),
            processor="image",
            remote_code=True,
        ),
        Model(
            DEEPSEEK,
            DEEPSEEK_V41_MODELS["DeepSeek-V4.1-Flash-1017"][1],
            "LOOPS_DEEPSEEK_TOKENIZER_CACHE",
            "<｜deepseek_image｜>",
            widened(pinned(DEEPSEEK_TOKENS)),
        ),
        Model(
            INKLING2_MODEL,
            INKLING2_REVISION,
            "LOOPS_INKLING_TOKENIZER_CACHE",
            "<|unused_200054|>",
            widened(pinned(INKLING2_TOKENS)),
        ),
    ]
}


def _processor(model: Model):
    if model.processor is None:
        return None
    pytest.importorskip("torch", reason="image processors need the vision extra")
    from transformers import AutoImageProcessor, AutoProcessor

    loader = AutoProcessor if model.processor == "auto" else AutoImageProcessor
    cache = os.environ.get(model.cache)
    if cache:
        return loader.from_pretrained(
            pinned_snapshot(cache, model.name, model.revision),
            local_files_only=True,
            trust_remote_code=model.remote_code,
        )
    if not os.environ.get("LOOPS_DOWNLOAD_CONTRACT_MODELS"):
        pytest.skip(f"set {model.cache} or LOOPS_DOWNLOAD_CONTRACT_MODELS=1")
    return loader.from_pretrained(
        model.name, revision=model.revision, trust_remote_code=model.remote_code
    )


@dataclass
class Subject:
    model: Model
    tokenizer: Any
    processor: Any
    renderer: Any

    def reference(self, messages, tools=TOOLS) -> list[int]:
        reference = self.model.reference
        if self.model.processor == "auto":
            return reference(self.tokenizer, self.processor, messages, tools)
        return reference(self.tokenizer, self.processor, messages, tools, pad=self.model.pad)

    def runs(self, ids) -> list[tuple[int, int]]:
        """Each run of the model's image pad in ``ids``, as ``(offset, length)``."""
        pad = self.tokenizer.convert_tokens_to_ids(self.model.pad)
        runs, at = [], 0
        while at < len(ids):
            if ids[at] == pad:
                end = at
                while end < len(ids) and ids[end] == pad:
                    end += 1
                runs.append((at, end - at))
                at = end
            else:
                at += 1
        return runs


@pytest.fixture(scope="module", params=sorted(MODELS))
def subject(request) -> Subject:
    model = MODELS[request.param]
    tokenizer = pinned_tokenizer(model.name, model.revision, model.cache)
    processor = _processor(model)
    renderer = create_renderer(model.name, tokenizer=tokenizer)
    if model.processor == "auto":
        # The renderer would load the processor by name, unpinned. Give it the pinned one.
        renderer._renderer._processor = processor
    return Subject(model, tokenizer, processor, renderer)


def chunks(rendered) -> list[ImageChunk]:
    return [c for c in rendered.prompt_input.chunks if isinstance(c, ImageChunk)]


# --- the contract ----------------------------------------------------------------------


def test_the_renderer_takes_images(subject):
    assert subject.renderer.supports_images


@pytest.mark.parametrize("label", sorted(CONVERSATIONS))
def test_an_image_prompt_is_the_references_tokens(subject, label):
    messages = CONVERSATIONS[label]
    rendered = subject.renderer.render(messages, TOOLS)
    assert list(rendered.ids) == subject.reference(messages)


@pytest.mark.parametrize("label", sorted(CONVERSATIONS))
def test_each_image_chunk_holds_its_own_image_on_its_own_run(subject, label):
    """The chunks carry the images in order, each on the run the reference gives it."""
    messages = CONVERSATIONS[label]
    rendered = subject.renderer.render(messages, TOOLS)
    assert [c.data for c in chunks(rendered)] == images_of(messages)
    assert image_placeholders(rendered.prompt_input) == subject.runs(subject.reference(messages))
    assert rendered.prompt_input.length == len(rendered.ids)


@pytest.mark.parametrize("label", sorted(CONVERSATIONS))
def test_training_marks_no_image_token_as_generated(subject, label):
    messages = [*CONVERSATIONS[label], ANSWER]
    conversation = subject.renderer.render_conversation(messages, TOOLS)
    runs = subject.runs(list(conversation.ids))
    assert len(runs) == len(images_of(messages))
    for offset, length in runs:
        assert not any(conversation.generated[offset : offset + length])
    assert any(conversation.generated)


@pytest.mark.parametrize("earlier", [False, True], ids=["text task", "image task"])
def test_a_tool_result_image_bridges_onto_the_sampled_tokens(subject, earlier):
    """A tool result with an image extends the sampled tokens, keeps the earlier images,
    and gives the new one the bytes and token count a full render gives it.

    Whether the bridge equals a full render depends on whether the template rewrites
    earlier reasoning, so each model's own tests check that.
    """
    task = user(text("Look at file a."), *([image(SMALL)] if earlier else []))
    tool = result(image(WIDE), text("This is a."))
    renderer = subject.renderer
    first = renderer.render([task], TOOLS)
    turn = renderer.render_conversation([task, CALL], TOOLS)
    # The call as the model samples it: the tokens training marks as generated.
    completion = tuple(
        token
        for token, owner, generated in zip(turn.ids, turn.owners, turn.generated, strict=True)
        if owner == 1 and generated
    )

    bridged = renderer.bridge(
        first.ids,
        completion,
        [tool],
        TOOLS,
        previous_messages=[task, CALL],
        previous_prompt_input=first.prompt_input,
    )

    assert bridged is not None
    assert bridged.ids[: len(first.ids) + len(completion)] == first.ids + completion
    [*_, new] = chunks(renderer.render([task, CALL, tool], TOOLS))
    assert [(c.data, c.expected_tokens) for c in chunks(bridged)] == [
        *((c.data, c.expected_tokens) for c in chunks(first)),
        (WIDE, new.expected_tokens),
    ]
    assert image_placeholders(bridged.prompt_input) == subject.runs(bridged.ids)
    assert bridged.prompt_input.length == len(bridged.ids)


def test_an_image_in_an_assistant_message_is_refused(subject):
    """A model writes text. Some templates would write the image among the tokens that
    train as sampled, so every renderer refuses it."""
    messages = [user(text("Draw a letter.")), {"role": "assistant", "content": [image(SMALL)]}]
    with pytest.raises(RenderingError):
        subject.renderer.render(messages, TOOLS)
    with pytest.raises(RenderingError):
        subject.renderer.render_conversation([*messages, ANSWER], TOOLS)
