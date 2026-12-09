"""Rows carry the sampler's temperature and cut-offs, so the trainer scores what was sampled.

The sampler reports each logprob after its temperature and cut-offs. Loops scores at
temperature 1 over the full vocabulary unless every datum names them, and it refuses a
request in which some datums carry an input and others don't.
"""

import asyncio
import json
import logging
import pickle
from dataclasses import replace
from types import SimpleNamespace

import pytest
from support.builders import make_config, make_rollout, make_sample
from support.fakes import FakeClient

from loops_cookbook.evidence import Sample, TrajectoryError
from loops_cookbook.rl.grpo import build_rows, normalize_sampling_inputs
from loops_cookbook.rl.loss import scored_datum
from loops_cookbook.rl.run import prepare_batch, row_record, sample_record
from loops_cookbook.rl.slices import whole
from loops_cookbook.rl.trainer import Trainer
from loops_cookbook.runtime.api import EpisodeResult

from .conftest import TASK_DIGEST, MemoryRuntime

INPUTS = ("temperatures", "min_p", "top_k", "top_p")
NEUTRAL = {"temperatures": 1.0, "min_p": 0.0, "top_k": 0.0, "top_p": 1.0}


def generation(identity, prompt, completion, **sampling):
    sample = make_sample(identity, tuple(prompt), tuple(completion), (-0.5,) * len(completion))
    return replace(sample, **sampling)


def rows_of(*chains, advantage=1.0):
    """One rollout per chain of samples, built into its rows."""
    return [
        row
        for i, chain in enumerate(chains)
        for row in build_rows(make_rollout("t", "g", f"r{i}", tuple(chain)), advantage)
    ]


def carried(row):
    return {name for name in INPUTS if name in row.datum.loss_fn_inputs}


def column(row, name):
    # The SDK holds the values as float32. Rounding to 6 digits gives back the setting.
    return [round(value, 6) for value in row.datum.loss_fn_inputs[name].data.tolist()]


def loops_accepts(datums):
    """Loops' own preflight: each input on every datum or on none, one value per target."""
    for name in INPUTS:
        present = [name in datum.loss_fn_inputs for datum in datums]
        assert all(present) or not any(present), f"{name} is on some datums but not all"
    for datum in datums:
        for name in INPUTS:
            if name in datum.loss_fn_inputs:
                tensor = datum.loss_fn_inputs[name]
                assert tensor.shape == [datum.model_input.length] == [len(tensor.data)]
                assert tensor.dtype == "float32"


# What a row carries


def test_a_batch_sampled_at_temperature_1_with_no_cut_off_carries_no_sampling_input():
    rows = normalize_sampling_inputs(
        rows_of([generation("a", [1, 2], [3, 4])], [generation("b", [1, 2], [5], top_k=-1)])
    )
    assert all(carried(row) == set() for row in rows)
    loops_accepts([row.datum for row in rows])


def test_a_temperature_reaches_every_datum_and_only_the_actions_take_it():
    rows = normalize_sampling_inputs(
        rows_of([generation("a", [1, 2, 3], [4, 5], temperature=0.7)], [generation("b", [1], [2])])
    )
    loops_accepts([row.datum for row in rows])
    assert all(carried(row) == {"temperatures"} for row in rows)
    hot, plain = rows
    # Prompt positions are neutral; the two sampled tokens are targets 2 and 3.
    assert column(hot, "temperatures") == [1.0, 1.0, 0.7, 0.7]
    assert column(plain, "temperatures") == [1.0]


def test_each_turn_of_a_chain_takes_its_own_settings_and_the_tool_results_stay_neutral():
    first = generation("a", [1, 2], [3, 4], temperature=0.5, top_k=20, min_p=0.25)
    # The environment adds token 9 before the second turn.
    second = generation("b", [1, 2, 3, 4, 9], [5, 6], top_p=0.9)
    (row,) = rows_of([first, second])
    assert row.actions == ((1, 3), (4, 6))
    assert column(row, "temperatures") == [1.0, 0.5, 0.5, 1.0, 1.0, 1.0]
    assert column(row, "min_p") == [0.0, 0.25, 0.25, 0.0, 0.0, 0.0]
    assert column(row, "top_k") == [0.0, 20.0, 20.0, 0.0, 0.0, 0.0]
    assert column(row, "top_p") == [1.0, 1.0, 1.0, 1.0, 0.9, 0.9]


def test_an_untrainable_generation_keeps_neutral_values_on_its_tokens():
    critic = replace(generation("a", [1, 2], [3, 4], temperature=0.2), trainable=False)
    agent = generation("b", [1, 2, 3, 4, 9], [5], temperature=1.0)
    rows = rows_of([critic, agent])
    assert all(carried(row) == set() for row in rows)


def test_a_greedy_generation_is_scored_at_temperature_1():
    rows = rows_of([generation("a", [1, 2], [3], temperature=0.0)])
    assert all(carried(row) == set() for row in rows)


def test_a_mixed_batch_carries_each_input_some_generation_set_on_every_row():
    rows = normalize_sampling_inputs(
        rows_of(
            [generation("a", [1, 2], [3], temperature=0.8)],
            [generation("b", [1, 2], [3, 4], top_k=40)],
            [generation("c", [1, 2], [3])],
        )
    )
    loops_accepts([row.datum for row in rows])
    assert [column(row, "temperatures") for row in rows] == [
        [1.0, 0.8],
        [1.0, 1.0, 1.0],
        [1.0, 1.0],
    ]
    assert [column(row, "top_k") for row in rows] == [[0.0, 0.0], [0.0, 40.0, 40.0], [0.0, 0.0]]
    assert all("top_p" not in row.datum.loss_fn_inputs for row in rows)


@pytest.mark.parametrize(
    ("loss_fn", "sent"), [("cispo", {"temperatures", "top_p"}), ("custom", set())]
)
def test_only_a_built_in_loss_gets_the_sampling_inputs(loss_fn, sent):
    """The custom path scores at temperature 1 over the full vocabulary, so it gets none."""
    hot = generation("a", [1, 2], [3], temperature=0.7, top_p=0.8)
    group = SimpleNamespace(
        members=[
            make_rollout("t", "g", "r0", (hot,), 1.0),
            make_rollout("t", "g", "r1", (generation("b", [1, 2], [4]),), 0.0),
        ]
    )
    settings = make_config(
        loss_fn="cispo", group_size=2, groups_per_step=1, max_group_losses=0
    ).training
    settings = settings.model_copy(update={"loss_fn": loss_fn})
    batch = whole(prepare_batch([group], settings))
    assert [carried(row) for row in batch.rows] == [sent, sent]
    assert all(carried(row.with_datum(scored_datum(row))) == sent for row in batch.rows)


# What reaches the trainer


async def test_a_batch_that_mixes_sampling_inputs_is_refused_before_any_call():
    client = FakeClient()
    t = Trainer(make_config(), None)
    t.client = client
    rows = rows_of([generation("a", [1, 2], [3], temperature=0.7)], [generation("b", [1], [2])])
    with pytest.raises(ValueError, match="normalize_sampling_inputs"):
        await t.accumulate(rows)
    assert client.fb_calls == []


async def test_a_run_sends_each_generations_temperature_on_every_datum(rl_run):
    class Reporting(MemoryRuntime):
        async def sample(self, attempt):
            conversation = attempt.services.model_access.llm().conversation()
            hot = attempt.spec.identity.rollout_id.endswith("r1")
            await conversation.generate(
                messages=[{"role": "user", "content": "x"}], temperature=0.5 if hot else 1.0
            )
            return EpisodeResult(task_digest=TASK_DIGEST)

    run, trainer, _ = rl_run(runtime=Reporting(), max_steps=1, trace="full")
    assert (await asyncio.wait_for(run.execute(), timeout=5)).ok
    (rows,) = trainer.rows
    loops_accepts([row.datum for row in rows])
    assert all(carried(row) == {"temperatures"} for row in rows)
    values = {value for row in rows for value in column(row, "temperatures")}
    assert values == {1.0, 0.5}
    batch = json.loads((run.out / "batches" / "step-0.json").read_text())
    assert batch["rows"] == [row_record(row) for row in rows]


async def test_the_runs_cut_offs_reach_the_sampler_and_the_trainer(rl_run):
    """[sampling] cut-offs apply to every generation whose request names none."""
    run, trainer, _ = rl_run(
        max_steps=1,
        **{"sampling.top_k": 20, "sampling.top_p": 0.95, "sampling.min_p": 0.05},
    )
    assert (await asyncio.wait_for(run.execute(), timeout=5)).ok
    (rows,) = trainer.rows
    assert all(carried(row) == {"min_p", "top_k", "top_p"} for row in rows)
    assert {value for row in rows for value in column(row, "top_k")} == {20.0}
    assert {round(value, 4) for row in rows for value in column(row, "top_p")} == {0.95}
    assert {round(value, 4) for row in rows for value in column(row, "min_p")} == {0.05}


class CutOffMetric(FakeClient):
    """A trainer that reports how many sampled tokens its own cut-off would have dropped."""

    async def forward_backward_async(self, data, loss_fn, loss_fn_config=None):
        future = await super().forward_backward_async(data, loss_fn, loss_fn_config)
        (await future.result_async()).metrics["mismatch_cutoff_forced_rate"] = 0.002
        return future


async def test_the_trainers_cut_off_metric_reaches_the_step():
    t = Trainer(make_config(trainer_checkpoint_every=0, sampler_checkpoint_every=0), None)
    t.client = CutOffMetric()
    await t.accumulate(normalize_sampling_inputs(rows_of([generation("a", [1, 2], [3], top_k=20)])))
    report = await t.commit(
        0, groups=1, rollouts=2, rewards=[1.0, 0.0], advantages_=[0.5, -0.5], sampled_versions=[0]
    )
    assert report.gauges()["train/mismatch_cutoff_forced_rate"] == pytest.approx(0.002)


# The custom-loss warning


@pytest.mark.parametrize("temperature", [0.7, 0.0])
async def test_a_custom_loss_warns_once_about_a_temperature_it_cannot_match(
    rl_run, caplog, temperature
):
    class Warm(MemoryRuntime):
        async def sample(self, attempt):
            conversation = attempt.services.model_access.llm().conversation()
            for _ in range(2):
                await conversation.generate(
                    messages=[{"role": "user", "content": "x"}], temperature=temperature
                )
            return EpisodeResult(task_digest=TASK_DIGEST)

    run, _, _ = rl_run(
        runtime=Warm(),
        max_steps=2,
        loss_fn="custom",
        custom_loss={"factory": "support.losses:make_policy_gradient"},
    )
    with caplog.at_level(logging.WARNING, logger="loops_cookbook.rl.run"):
        assert (await asyncio.wait_for(run.execute(), timeout=5)).ok
    warnings = [record for record in caplog.records if "custom loss" in record.getMessage()]
    assert len(warnings) == 1
    assert f"temperature {temperature:g}" in warnings[0].getMessage()


# The record of a generation


def test_a_generation_records_the_settings_it_was_sampled_with():
    sample = generation("a", [1, 2], [3], temperature=0.7, top_k=50, top_p=0.95, min_p=0.05)
    record = sample_record(sample, tokens=False)
    recorded = (record["temperature"], record["top_k"], record["top_p"], record["min_p"])
    assert recorded == (0.7, 50, 0.95, 0.05)
    restored = pickle.loads(pickle.dumps(sample))
    assert (restored.temperature, restored.top_k, restored.top_p, restored.min_p) == recorded


def test_a_generation_recorded_before_the_settings_were_reads_as_neutral():
    record = sample_record(generation("a", [1, 2], [3]), tokens=True)
    old = {
        key: value
        for key, value in record.items()
        if key not in ("temperature", "top_k", "top_p", "min_p")
    }
    sample = Sample(
        **{
            **old,
            "prompt_chunks": generation("a", [1, 2], [3]).prompt_chunks,
        }
    )
    assert (sample.temperature, sample.top_k, sample.top_p, sample.min_p) == (1.0, -1, 1.0, 0.0)
    assert all(carried(row) == set() for row in rows_of([sample]))


@pytest.mark.parametrize(
    "sampling",
    [
        {"temperature": -0.1},
        {"temperature": float("inf")},
        {"top_p": 0.0},
        {"top_p": 1.5},
        {"min_p": -0.1},
        {"min_p": 1.5},
        {"top_k": 1.5},
    ],
)
def test_a_setting_no_sampler_could_have_used_is_refused(sampling):
    with pytest.raises(TrajectoryError):
        generation("a", [1, 2], [3], **sampling)
