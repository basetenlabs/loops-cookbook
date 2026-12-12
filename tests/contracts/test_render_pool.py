"""Rendering on a pool's threads gives the sampler exactly what rendering on the loop does.

Real tokenizers and renderers: many conversations at once, each turn bridged from
the last sample through one shared renderer and tokenizer, against the same
conversations rendered one at a time on the event loop. Every prompt the sampler
receives, chunk structure included, and every sample must be byte-identical.
"""

import asyncio
import functools
import itertools
import random
import sys
import threading
from types import SimpleNamespace

from support.leases import lease
from support.recording_tokenizer import record_writes

from loops_cookbook.llm.client import Renderers
from loops_cookbook.llm.factory import create_renderer
from loops_cookbook.llm.render_pool import RenderPool
from loops_cookbook.model_access.lease import DirectModelAccess

from .conftest import pinned_tokenizer

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    }
]
WORDS = [
    *[
        "the",
        "court",
        "held",
        "that",
        "plaintiff's",
        "motion",
        "§",
        "12(b)(6)",
        "indemnification",
        "€1,234.56",
    ],
    *[
        "naïve",
        "café",
        "数据",
        "таблица",
        "🚀",
        "def",
        "f(x):",
        "return",
        "x",
        "**",
        "2",
        "|",
        "col",
        "|",
        "col",
        "|",
    ],
    "\t",
    "\n",
    "    ",
]
CONVERSATIONS, TURNS = 24, 6


class Sampler:
    """Answers every turn with a call to ``bash``, and keeps every prompt it was sent."""

    def __init__(self, reply, seed):
        self.reply, self.rng, self.prompts = reply, random.Random(seed), []

    async def sample_async(self, prompt, **kwargs):
        self.prompts.append(prompt.model_dump_json())
        await asyncio.sleep(self.rng.uniform(0, 0.01))  # interleave the conversations
        return SimpleNamespace(
            prompt_token_ids=prompt.to_ints(),
            policy_version=0,
            sequences=[
                SimpleNamespace(
                    tokens=list(self.reply),
                    logprobs=[-0.1] * len(self.reply),
                    stop_reason="stop",
                    sequence_id=None,
                )
            ],
        )


def _text(rng, words):
    return " ".join(rng.choice(WORDS) for _ in range(words))


async def _conversation(renderers, reply, seed):
    """One agent's turns: a user task, then a tool result after every call."""
    rng = random.Random(seed)
    sampler = Sampler(reply, seed)
    conversation = DirectModelAccess(lease(sampler), renderers).llm().conversation()
    history = [{"role": "user", "content": _text(rng, rng.randint(20, 400))}]
    samples = []
    for turn in range(TURNS):
        response = await conversation.generate(messages=history, tools=TOOLS, max_tokens=64)
        samples.append((tuple(response.sample.prompt_ids), tuple(response.sample.completion_ids)))
        size = rng.choice([10, 200, 2_000, 12_000])
        result = {"role": "tool", "tool_call_id": f"call_{turn}", "content": _text(rng, size)}
        history = [*history, response.history_message, result]
    return sampler.prompts, samples


async def test_pooled_renders_match_the_loop_byte_for_byte(tool_call_model):
    tokenizer, renderer, prefix = tool_call_model
    call = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
    reply = tokenizer.encode(prefix + call + "<|im_end|>", add_special_tokens=False)

    on_loop = Renderers(renderer)
    expected = [await _conversation(on_loop, reply, seed) for seed in range(CONVERSATIONS)]

    pool = RenderPool(4)
    try:
        pooled = Renderers(renderer, pool=pool)
        got = await asyncio.gather(
            *(_conversation(pooled, reply, seed) for seed in range(CONVERSATIONS))
        )
    finally:
        pool.close()
    assert got == expected


def _call_reply(renderer):
    """The tokens a model generates for one call to ``bash``, as its template writes them."""
    call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_0",
                "type": "function",
                "function": {"name": "bash", "arguments": {"command": "ls"}},
            }
        ],
    }
    rendered = renderer.render_conversation([{"role": "user", "content": "go"}, call], TOOLS)
    return [
        token
        for token, owner, generated in zip(
            rendered.ids, rendered.owners, rendered.generated, strict=True
        )
        if owner == 1 and generated
    ]


def _state(obj, seen=None):
    """A fingerprint of a renderer's own state: each attribute's identity, and the size
    of each container. Writing to shared state, such as filling a cache or loading a
    processor, changes it."""
    seen = set() if seen is None else seen
    if id(obj) in seen or not hasattr(obj, "__dict__"):
        return None
    seen.add(id(obj))
    fingerprint = {}
    for name, value in vars(obj).items():
        if name in ("render", "bridge"):  # the test's own wrappers
            continue
        if isinstance(value, dict | list | set):
            fingerprint[name] = (id(value), len(value))
        elif type(value).__module__.split(".")[0] in ("renderers", "loops_cookbook"):
            fingerprint[name] = (id(value), _state(value, seen))
        else:
            fingerprint[name] = id(value)
    return fingerprint


async def test_a_multimodal_renderer_pools_byte_for_byte_in_a_run_without_images(
    multimodal_model,
):
    """A multimodal renderer pools only when the run says no prompt has images.

    A cold renderer takes calls from every pool thread at once. Every prompt and sample
    must match a one-at-a-time render on the loop, the calls must really overlap, and the
    renderer's own state, including its image cache and processor, must not change.
    """
    name, tokenizer = multimodal_model
    on_loop = create_renderer(name, tokenizer=tokenizer)
    reply = _call_reply(on_loop)
    expected = [
        await _conversation(Renderers(on_loop, images=False), reply, seed)
        for seed in range(CONVERSATIONS)
    ]

    renderer = create_renderer(name, tokenizer=tokenizer)
    assert renderer.thread_safe is False
    if name in ("thinkingmachines/Inkling", "thinkingmachines/Inkling-2-Small"):
        # Their encodes switch split_special_tokens on the shared tokenizer, so they
        # stay on the loop even without images.
        assert renderer.thread_safe_without_images is False
        return
    before = _state(renderer)
    threads, in_flight = [], [0, 0]
    lock = threading.Lock()
    for method_name in ("render", "bridge"):
        method = getattr(renderer, method_name)

        @functools.wraps(method)  # keeps the signature the client reads
        def recorded(*args, _method=method, **kwargs):
            with lock:
                threads.append(threading.current_thread().name)
                in_flight[0] += 1
                in_flight[1] = max(in_flight)
            try:
                return _method(*args, **kwargs)
            finally:
                with lock:
                    in_flight[0] -= 1

        setattr(renderer, method_name, recorded)
    switch = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # switch threads as often as Python allows
    pool = RenderPool(8)
    try:
        pooled = Renderers(renderer, pool=pool, images=False)
        got = await asyncio.gather(
            *(_conversation(pooled, reply, seed) for seed in range(CONVERSATIONS))
        )
    finally:
        pool.close()
        sys.setswitchinterval(switch)
    assert got == expected
    assert threads and all(thread.startswith("render") for thread in threads)
    assert in_flight[1] > 1
    assert _state(renderer) == before


async def test_real_renders_bridges_and_parses_write_nothing_to_the_shared_tokenizer(
    tool_call_model,
):
    """Every call a conversation makes through the renderer only reads the backend."""
    tokenizer, renderer, prefix = tool_call_model
    call = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
    reply = tokenizer.encode(prefix + call + "<|im_end|>", add_special_tokens=False)
    backend = tokenizer._tokenizer
    writes = record_writes(tokenizer)
    pool = RenderPool(4)
    try:
        pooled = Renderers(renderer, pool=pool)
        await asyncio.gather(*(_conversation(pooled, reply, seed) for seed in range(4)))
    finally:
        pool.close()
        tokenizer._tokenizer = backend
    assert writes == []


async def test_pooled_kimi_renders_match_the_loop_byte_for_byte(kimi_tokenizer):
    """Kimi K3.1 Pro's tokenizer is tiktoken, which keeps no per-call state to share.

    The results carry no tool name, so each bridge names them by the sampled call.
    """
    from loops_cookbook.llm.factory import create_renderer

    renderer = create_renderer(kimi_tokenizer.name_or_path, tokenizer=kimi_tokenizer)
    reply = kimi_tokenizer.encode(
        "Run it.<|close|>think<|sep|><|open|>response<|sep|><|close|>response<|sep|>"
        '<|open|>tools<|sep|><|open|>call tool="bash" index="1"<|sep|>'
        '<|open|>argument key="command" type="string"<|sep|>ls<|close|>argument<|sep|>'
        "<|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>",
        add_special_tokens=False,
    )
    assert renderer.thread_safe
    on_loop = Renderers(renderer)
    expected = [await _conversation(on_loop, reply, seed) for seed in range(CONVERSATIONS)]
    pool = RenderPool(4)
    try:
        pooled = Renderers(renderer, pool=pool)
        got = await asyncio.gather(
            *(_conversation(pooled, reply, seed) for seed in range(CONVERSATIONS))
        )
    finally:
        pool.close()
    assert got == expected
    # Each turn's prompt extends the last sample's tokens, so the bridge ran every time.
    for _, samples in got:
        for (prompt, completion), (following, _) in itertools.pairwise(samples):
            assert following[: len(prompt) + len(completion)] == prompt + completion


async def test_pooled_inkling2_renders_match_the_loop_byte_for_byte(inkling2_tokenizer):
    """Inkling 2 stays on the loop under a pool, because its encodes switch
    ``split_special_tokens`` on the tokenizer that every thread would share."""
    renderer = create_renderer(inkling2_tokenizer.name_or_path, tokenizer=inkling2_tokenizer)
    reply = _call_reply(renderer)
    assert renderer.thread_safe is False
    on_loop = Renderers(renderer)
    expected = [await _conversation(on_loop, reply, seed) for seed in range(CONVERSATIONS)]
    pool = RenderPool(4)
    try:
        pooled = Renderers(renderer, pool=pool)
        got = await asyncio.gather(
            *(_conversation(pooled, reply, seed) for seed in range(CONVERSATIONS))
        )
    finally:
        pool.close()
    assert got == expected
    # Each turn's prompt extends the last sample's tokens.
    for _, samples in got:
        for (prompt, completion), (following, _) in itertools.pairwise(samples):
            assert following[: len(prompt) + len(completion)] == prompt + completion


async def test_pooled_muse_renders_match_the_loop_byte_for_byte():
    """Muse Spark Open's renderer writes text in Python and tokenizes it in one call."""
    from .test_muse_spark_extension import MODEL, OPTIONS, REVISION

    tokenizer = pinned_tokenizer(MODEL, REVISION, "LOOPS_MUSE_TOKENIZER_CACHE")
    renderer = create_renderer(MODEL, tokenizer=tokenizer, chat_template_kwargs=OPTIONS)
    reply = _call_reply(renderer)
    assert renderer.thread_safe
    on_loop = Renderers(renderer)
    expected = [await _conversation(on_loop, reply, seed) for seed in range(CONVERSATIONS)]
    pool = RenderPool(4)
    try:
        pooled = Renderers(renderer, pool=pool)
        got = await asyncio.gather(
            *(_conversation(pooled, reply, seed) for seed in range(CONVERSATIONS))
        )
    finally:
        pool.close()
    assert got == expected


DEEPSEEK_REPLY = (
    'Run it.</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="bash">\n'
    '<｜DSML｜ parameter name="command" string="true">ls</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>"
)


async def test_pooled_deepseek_renders_match_the_loop_byte_for_byte(deepseek_v41):
    """DeepSeek-V4.1 tokenizes with offsets, through the backend that the threads share."""
    from loops_cookbook.llm.factory import create_renderer

    _, tokenizer, _ = deepseek_v41
    renderer = create_renderer(tokenizer.name_or_path, tokenizer=tokenizer)
    reply = tokenizer.encode(DEEPSEEK_REPLY, add_special_tokens=False)
    on_loop = Renderers(renderer)
    expected = [await _conversation(on_loop, reply, seed) for seed in range(CONVERSATIONS)]
    pool = RenderPool(4)
    try:
        pooled = Renderers(renderer, pool=pool)
        got = await asyncio.gather(
            *(_conversation(pooled, reply, seed) for seed in range(CONVERSATIONS))
        )
    finally:
        pool.close()
    assert got == expected
    # Each turn's prompt extends the last sample's tokens, so the bridge ran every time.
    for _, samples in got:
        for (prompt, completion), (following, _) in itertools.pairwise(samples):
            assert following[: len(prompt) + len(completion)] == prompt + completion


async def test_deepseek_renders_bridges_and_parses_write_nothing_to_the_shared_tokenizer(
    deepseek_v41,
):
    from loops_cookbook.llm.factory import create_renderer

    _, tokenizer, _ = deepseek_v41
    renderer = create_renderer(tokenizer.name_or_path, tokenizer=tokenizer)
    reply = tokenizer.encode(DEEPSEEK_REPLY, add_special_tokens=False)
    backend = tokenizer._tokenizer
    writes = record_writes(tokenizer)
    pool = RenderPool(4)
    try:
        pooled = Renderers(renderer, pool=pool)
        await asyncio.gather(*(_conversation(pooled, reply, seed) for seed in range(4)))
    finally:
        pool.close()
        tokenizer._tokenizer = backend
    assert writes == []
