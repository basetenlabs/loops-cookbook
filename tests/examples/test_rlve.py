"""The RLVE cryptarithmetic example: problems generated from a seed, one model call."""

import pytest
from cryptarithmetic import Cryptarithmetic
from rlve_episode import RlveEpisode
from support.harness import Renderer

from loops_cookbook.llm.rendering import ParsedReply

LEVEL, SEED = 2, 7


def answer(values):
    return "<answer>" + " ".join(map(str, values)) + "</answer>"


def solution(level=LEVEL, seed=SEED):
    """The hidden values of d[0], d[1], ..., which make the sum hold."""
    return Cryptarithmetic(level, seed).values


def wrong(level=LEVEL, seed=SEED):
    """A permutation of the digits that doesn't make the sum hold."""
    values = solution(level, seed)
    problem = Cryptarithmetic(level, seed)
    for i in range(1, len(values)):
        swapped = list(values)
        swapped[0], swapped[i] = swapped[i], swapped[0]
        if not problem.correct(answer(swapped)):
            return swapped
    raise AssertionError("every swap solved the problem")


def player(monkeypatch, reply):
    """The model, replying ``reply``; it records the prompt it was shown."""
    prompts = []
    render = Renderer.render

    def record(self, messages, tools):
        prompts.append(list(messages))
        return render(self, messages, tools)

    def parse(self, prompt_ids, completion_ids, tools):
        return ParsedReply(reply, None, (), None, {"role": "assistant", "content": reply})

    monkeypatch.setattr(Renderer, "render", record)
    monkeypatch.setattr(Renderer, "parse", parse)
    return prompts


async def play(make, stop_reason="stop"):
    built = await make(
        episode=RlveEpisode,
        sandbox=False,
        agent_timeout=30.0,
        rollout_timeout=60.0,
        tasks=({"id": f"L{LEVEL}-{SEED}", "level": LEVEL, "seed": SEED},),
        options={},
    )
    built.rig.sampler.stop_reason = stop_reason
    result = await built.rig.rollout("g-r1", built.task)
    await built.rig.driver.drain()
    return result


@pytest.mark.parametrize("level", [1, 2, 6])
def test_a_seed_is_one_problem_and_its_hidden_values_solve_it(level):
    for seed in range(20):
        problem = Cryptarithmetic(level, seed)
        assert problem.base == 3 + level
        assert sorted(problem.values) == list(range(problem.base))
        assert problem.correct(answer(problem.values))
        assert Cryptarithmetic(level, seed).prompt() == problem.prompt()
    assert Cryptarithmetic(level, 1).prompt() != Cryptarithmetic(level, 2).prompt()


async def test_a_correct_answer_scores_one(make, monkeypatch):
    prompts = player(monkeypatch, f"Working through the columns.\n{answer(solution())}")
    result = await play(make)
    assert result.reward == 1.0
    assert result.metadata["cut_off"] is False and result.metadata["tagged"] is True
    assert result.trains
    [[message]] = prompts
    assert message["content"].startswith("Now consider a number system with base 5")
    assert message["content"].endswith("between <answer> and </answer>.")


async def test_an_answer_that_breaks_the_sum_scores_zero(make, monkeypatch):
    player(monkeypatch, answer(wrong()))
    result = await play(make)
    assert result.reward == 0.0 and result.metadata["tagged"] is True
    assert result.trains


@pytest.mark.parametrize(
    "reply",
    [
        " ".join(map(str, solution())),  # no <answer> block
        "<answer>zero one two three four</answer>",
        "<answer>" + " ".join(map(str, solution()[:-1])) + "</answer>",  # a digit short
        "<answer>0 0 1 2 3</answer>",  # a repeated digit
        "",
    ],
    ids=["untagged", "not-numbers", "too-few", "repeated", "empty"],
)
async def test_a_malformed_answer_scores_zero(make, monkeypatch, reply):
    player(monkeypatch, reply)
    result = await play(make)
    assert result.reward == 0.0
    assert result.metadata["tagged"] is ("<answer>" in reply)
    assert result.trains


@pytest.mark.parametrize(
    "first,last,reward",
    [(wrong(), solution(), 1.0), (solution(), wrong(), 0.0)],
    ids=["last-correct", "last-wrong"],
)
async def test_only_the_last_answer_block_counts(make, monkeypatch, first, last, reward):
    player(monkeypatch, f"{answer(first)}\nOn reflection:\n{answer(last)}")
    result = await play(make)
    assert result.reward == reward


async def test_a_reply_cut_off_at_the_limit_scores_zero_and_still_trains(make, monkeypatch):
    player(monkeypatch, answer(solution()))  # even an answer that would have solved it
    result = await play(make, stop_reason="length")
    assert result.reward == 0.0 and result.metadata["cut_off"] is True
    assert result.trains
