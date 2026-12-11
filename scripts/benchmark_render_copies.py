"""Measure the CPU that one generation costs the event loop, on a synthetic long conversation.

The conversation has 40 turns, tool results of about 5,000 characters, a history of about
100,000 tokens at the end, and 45 tool declarations. A renderer that does no work of its
own stands in for the model's, so the time is the cookbook's. The script prints the mean
CPU time of one ``generate`` call from the tenth turn on, and a digest of everything the
sampler and the transcript received. Run it on two commits and compare the digests to
check that nothing a trainer, sampler or grader receives changed.

    uv run python scripts/benchmark_render_copies.py
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from renderers.base import ParsedToolCall
from support.fakes import FakePrime
from support.leases import lease

from loops_cookbook.llm.client import Renderers
from loops_cookbook.llm.prime import PrimeRenderer
from loops_cookbook.llm.transcript import thaw
from loops_cookbook.model_access.lease import DirectModelAccess

TURNS = 40
MEASURED_FROM = 10
RESULT_CHARACTERS = 5_000
TOOLS = 45
CHARACTERS_PER_TOKEN = 4


def tool_declarations() -> list[dict]:
    declarations = []
    for index in range(TOOLS):
        properties = {
            f"field_{field}": {
                "type": "string",
                "description": "A field of the node, described at some length. " * 2,
                "enum": ["alpha", "beta", "gamma", "delta"],
            }
            for field in range(6)
        }
        properties["options"] = {
            "type": "object",
            "properties": {"values": {"type": "array", "items": {"type": "number"}}},
            "required": ["values"],
        }
        declarations.append(
            {
                "type": "function",
                "function": {
                    "name": f"tool_{index}",
                    "description": "What the tool does and when to call it. " * 6,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": ["field_0", "field_1"],
                        "additionalProperties": False,
                    },
                },
            }
        )
    return declarations


class SizedPrime(FakePrime):
    """A Prime renderer that writes one token for every four characters."""

    reads_calls_whole = True

    def __init__(self):
        super().__init__()
        self.renders = 0

    def render(self, messages, **kwargs):
        self.renders += 1
        return super().render(messages, **kwargs)

    def _render(self, messages):
        ids = []
        for index, message in enumerate(messages):
            ids.append(100 + index)
            for key in ("content", "reasoning_content"):
                text = message.get(key)
                if isinstance(text, str):
                    ids.extend([10] * (len(text) // CHARACTERS_PER_TOKEN))
        return SimpleNamespace(token_ids=ids, multi_modal_data=None)

    def parse_response(self, completion, *, prompt_ids, tools):
        calls = [
            ParsedToolCall(
                raw="",
                name=f"tool_{index}",
                arguments={"field_0": "a" * 40, "options": {"values": [1, 2.5, 3]}},
                id=f"call_{len(prompt_ids)}_{index}",
            )
            for index in range(2)
        ]
        return SimpleNamespace(
            content=None,
            reasoning_content="The next step is to look at the node first. " * 25,
            tool_calls=calls,
            reasoning_complete=True,
        )


class Sampler:
    """Answers every prompt with two tokens, and keeps a digest of each prompt."""

    def __init__(self):
        self.digest = hashlib.sha256()

    async def sample_async(self, prompt, **kwargs):
        ids = prompt.to_ints()
        self.digest.update(len(ids).to_bytes(8, "little"))
        self.digest.update(hashlib.sha256(repr(ids).encode()).digest())
        return SimpleNamespace(
            prompt_token_ids=ids,
            policy_version=0,
            sequences=[
                SimpleNamespace(
                    tokens=[5, 6], logprobs=[-0.1, -0.2], stop_reason="stop", sequence_id=None
                )
            ],
        )


async def run() -> None:
    transcripts = []
    sampler = Sampler()
    held = lease(sampler, transcripts=transcripts)
    prime = SizedPrime()
    model = DirectModelAccess(held, Renderers(PrimeRenderer(prime)))
    chat = model.llm().conversation()
    tools = tool_declarations()
    history = [
        {"role": "system", "content": "You build workflows. " * 100},
        {"role": "user", "content": "Build me a workflow that syncs two systems."},
    ]
    spent = []
    for turn in range(TURNS):
        sent = deepcopy(history)
        sent_tools = deepcopy(tools)
        # Thread time counts the event loop's thread alone, not a render pool's workers.
        started = time.thread_time()
        response = await chat.generate(messages=sent, tools=sent_tools, max_tokens=64)
        elapsed = time.thread_time() - started
        if turn >= MEASURED_FROM:
            spent.append(elapsed)
        history = [*history, response.history_message]
        for call in response.history_message["tool_calls"]:
            history.append(
                {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": f"Result of {call['id']}. " * (RESULT_CHARACTERS // 25),
                }
            )
    sealed = await held.seal()
    assert sealed.transcript is not None
    written = json.dumps(
        [
            [thaw(turn.turn.messages), list(turn.turn.tools), turn.turn.extends is not None]
            for turn in sealed.transcript.turns
        ]
    )
    print(f"mean_cpu_ms_per_generation {sum(spent) / len(spent) * 1000:.2f}")
    print(f"final_prompt_tokens {len(sealed.samples[-1].prompt_ids)}")
    print(f"renders {prime.renders} bridges {len(prime.bridge_calls)}")
    print(f"prompts_sha256 {sampler.digest.hexdigest()}")
    print(f"transcript_sha256 {hashlib.sha256(written.encode()).hexdigest()}")
    print(
        f"tool_digests_sha256 {hashlib.sha256(json.dumps(sorted(sealed.transcript.tools)).encode()).hexdigest()}"
    )


if __name__ == "__main__":
    asyncio.run(run())
