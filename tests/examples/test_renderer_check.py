"""The renderer check's image tasks: pictures reach the model, and only reading them scores."""

import asyncio
import io
import json
from pathlib import Path

import pytest
from episode import IMAGE_TOOLS, TOOLS, TURN_COST, CheckTask, RendererCheckEpisode, picture
from PIL import Image
from renderers.base import ParsedToolCall
from support.harness import Renderer, Sampler

from loops_cookbook.llm.rendering import ParsedReply

TASKS = Path(__file__).resolve().parents[2] / "examples/renderer_check/image_tasks.jsonl"
APP = "def helper(items):\n    return sum(items)\n"


def say(text):
    return ParsedReply(text, None, (), None, {"role": "assistant", "content": text})


def use(name, arguments):
    call = ParsedToolCall(raw=json.dumps(arguments), name=name, arguments=arguments, id="c0")
    native = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"type": "function", "id": "c0", "function": {"name": name, "arguments": arguments}}
        ],
    }
    return ParsedReply("", None, (call,), None, native)


@pytest.fixture
def scripted(monkeypatch):
    """``scripted(*replies)``: the model gives these replies in turn; returns each prompt
    and the tools it was offered."""
    seen = []

    def start(*replies):
        queue = list(replies)
        render = Renderer.render

        def record(self, messages, tools):
            seen.append((messages, tools))
            return render(self, messages, tools)

        monkeypatch.setattr(Renderer, "render", record)
        monkeypatch.setattr(Renderer, "parse", lambda self, *args: queue.pop(0))
        return seen

    return start


def task(**fields):
    base = {"id": "t", "name": "t", "files": {"app.py": APP}, "expected_files": {"app.py": APP}}
    return base | fields


async def test_a_rollout_that_times_out_after_solving_scores_by_its_turns(
    make, scripted, monkeypatch
):
    """Its turns are counted as they are sampled, not only when the episode ends."""
    scripted(use("read_file", {"path": "app.py"}), use("set_setting", {"key": "port", "value": 1}))
    sample = Sampler.sample_async

    async def third_hangs(self, prompt, **kwargs):
        if self.calls == 2:
            await asyncio.sleep(60)
        return await sample(self, prompt, **kwargs)

    monkeypatch.setattr(Sampler, "sample_async", third_hangs)
    value = task(instruction="Set port to 1.", expected_settings={"port": 1})
    built = await make(
        episode=RendererCheckEpisode, sandbox=False, tasks=(value,), options={"max_turns": 4}
    )
    result = await built.rig.rollout("g-r1", built.task)
    await built.rig.driver.drain()
    assert result.reward == pytest.approx(1.0 - TURN_COST)


@pytest.mark.parametrize("line", TASKS.read_text().splitlines())
def test_every_image_task_loads_and_has_its_answer_only_in_pictures(line):
    loaded = CheckTask.model_validate(json.loads(line))
    assert loaded.pictures or loaded.attached
    drawn = [*loaded.pictures.values(), *([loaded.attached] if loaded.attached else [])]
    # A picture may name another picture file, which the instruction never spells out.
    assert not any(text in loaded.instruction for text in drawn)


async def test_a_viewed_picture_arrives_as_an_image_in_the_tool_result(make, scripted):
    seen = scripted(
        use("view_image", {"path": "config.png"}),
        use("set_setting", {"key": "port", "value": 8125}),
        say("Done."),
    )
    value = task(
        instruction="Store the setting in config.png.",
        pictures={"config.png": "port = 8125"},
        expected_settings={"port": 8125},
    )
    built = await make(
        episode=RendererCheckEpisode,
        sandbox=False,
        tasks=(value,),
        options={"max_turns": 4, "images": True},
    )
    result = await built.rig.rollout("g-r1", built.task)
    await built.rig.driver.drain()
    assert result.reward > 0
    messages, tools = seen[1]
    assert tools == IMAGE_TOOLS
    assert messages[-1]["role"] == "tool"
    assert messages[-1]["content"][0] == {"type": "image", "image": picture("port = 8125")}


async def test_an_attached_picture_rides_with_the_instruction(make, scripted):
    seen = scripted(say("Nothing to do."))
    value = task(instruction="Read the attached picture.", attached="running_sum")
    built = await make(
        episode=RendererCheckEpisode,
        sandbox=False,
        tasks=(value,),
        options={"max_turns": 2, "images": True},
    )
    await built.rig.rollout("g-r1", built.task)
    await built.rig.driver.drain()
    [(messages, _)] = seen
    assert messages[1]["content"] == [
        {"type": "text", "text": "Read the attached picture."},
        {"type": "image", "image": picture("running_sum")},
    ]


async def test_without_the_images_option_no_picture_is_sent(make, scripted):
    seen = scripted(use("view_image", {"path": "config.png"}), say("Done."))
    value = task(instruction="Look.", pictures={"config.png": "port = 1"}, attached="x")
    built = await make(
        episode=RendererCheckEpisode, sandbox=False, tasks=(value,), options={"max_turns": 3}
    )
    await built.rig.rollout("g-r1", built.task)
    await built.rig.driver.drain()
    (first, tools), (second, _) = seen
    assert tools == TOOLS
    assert first[1]["content"] == "Look."
    assert json.loads(second[-1]["content"]) == {"error": "there is no tool 'view_image'"}


def test_a_picture_of_several_lines_draws_each_line():
    one, three = (
        Image.open(io.BytesIO(picture(text))) for text in ("a = 1", "a = 1\nb = 2\nc = 3")
    )
    assert three.height > 2 * one.height


@pytest.mark.parametrize(
    ("replies", "reward"),
    [
        ([use("set_setting", {"key": "port", "value": 1}), say("Done.")], 1.0 - TURN_COST),
        (
            [
                use("read_file", {"path": "app.py"}),
                use("set_setting", {"key": "port", "value": 1}),
                say("Done."),
            ],
            1.0 - 2 * TURN_COST,
        ),
        ([use("set_setting", {"key": "port", "value": "1"}), say("Done.")], 0.0),
    ],
    ids=["solved-in-two-turns", "solved-in-three-turns", "wrong"],
)
async def test_a_solved_task_scores_less_for_each_extra_turn(make, scripted, replies, reward):
    scripted(*replies)
    value = task(instruction="Set port to 1.", expected_settings={"port": 1})
    built = await make(
        episode=RendererCheckEpisode, sandbox=False, tasks=(value,), options={"max_turns": 4}
    )
    result = await built.rig.rollout("g-r1", built.task)
    await built.rig.driver.drain()
    assert result.reward == pytest.approx(reward)


@pytest.mark.parametrize("line", TASKS.read_text().splitlines())
def test_every_task_picture_has_odd_sides(line):
    """Every model's patch is an even number of pixels, so no picture fits a patch grid."""
    loaded = CheckTask.model_validate(json.loads(line))
    for text in [*loaded.pictures.values(), *([loaded.attached] if loaded.attached else [])]:
        width, height = Image.open(io.BytesIO(picture(text))).size
        assert width % 2 == height % 2 == 1
