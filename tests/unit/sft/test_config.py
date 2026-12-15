"""SFT config validation: what a config must and must not say."""

import re

import pytest
from pydantic import ValidationError
from support.configs import SFT_MINIMAL, merged
from support.rl_sft import chat_row

from loops_cookbook.sft.config import Config


def test_one_validation_source_at_most(sft_config):
    with pytest.raises(ValidationError, match="not both"):
        sft_config(validation=[chat_row(("q", "a"))], data={"validation_fraction": 0.1})


def test_an_optimizer_to_start_from_needs_the_weights_it_comes_with(sft_config):
    with pytest.raises(ValidationError, match="set init_from"):
        sft_config(training={"init_from_optimizer": True})


def test_sft_requires_a_sequence_budget(sft_config):
    with pytest.raises(ValidationError, match=r"model\.max_seq_len"):
        sft_config(model={"max_seq_len": None})


def _leaves(table, prefix=""):
    for key, value in table.items():
        if isinstance(value, dict):
            yield from _leaves(value, f"{prefix}{key}.")
        else:
            yield f"{prefix}{key}"


@pytest.mark.parametrize("path", sorted(set(_leaves(SFT_MINIMAL)) - {"recipe"}))
def test_every_required_setting_is_refused_when_missing(path):
    *sections, leaf = path.split(".")
    values = merged(SFT_MINIMAL)
    table = values
    for section in sections:
        table = table[section]
    del table[leaf]
    with pytest.raises(ValidationError, match=rf"{re.escape(path)}\n  Field required"):
        Config.model_validate(values)


def test_decision_config_accepts_slot_readout_with_brier_weight_and_row_mean(sft_config):
    cfg = sft_config(
        data={"format": "decision"},
        training={
            "loss": "slot_readout",
            "brier_weight": 1.0,
            "loss_aggregation": "row_mean",
        },
    )
    assert cfg.data.format == "decision"
    assert cfg.training.loss == "slot_readout"
    assert cfg.training.brier_weight == 1.0
    assert cfg.training.loss_aggregation == "row_mean"

    zero_brier = sft_config(
        data={"format": "decision"},
        training={
            "loss": "slot_readout",
            "brier_weight": 0.0,
            "loss_aggregation": "row_mean",
        },
    )
    assert zero_brier.training.brier_weight == 0.0


@pytest.mark.parametrize(
    ("data", "training", "match"),
    [
        ({"format": "decision"}, {}, 'format = "decision" requires'),
        (
            {"format": "chat"},
            {"loss": "slot_readout", "brier_weight": 1.0, "loss_aggregation": "row_mean"},
            'loss = "slot_readout" requires',
        ),
        (
            {"format": "tokens"},
            {"loss": "slot_readout", "brier_weight": 1.0, "loss_aggregation": "row_mean"},
            'loss = "slot_readout" requires',
        ),
        (
            {"format": "decision"},
            {"loss": "slot_readout", "loss_aggregation": "row_mean"},
            "requires brier_weight",
        ),
        (
            {"format": "decision"},
            {"loss": "slot_readout", "brier_weight": 1.0, "loss_aggregation": "sum"},
            'loss_aggregation = "row_mean"',
        ),
        (
            {"format": "decision"},
            {"loss": "slot_readout", "brier_weight": 1.0, "loss_aggregation": "token_mean"},
            'loss_aggregation = "row_mean"',
        ),
        (
            {"format": "chat"},
            {"brier_weight": 1.0},
            "brier_weight applies only",
        ),
        (
            {"format": "chat"},
            {"loss_aggregation": "row_mean"},
            'loss_aggregation = "row_mean" applies only',
        ),
        (
            {"format": "decision"},
            {"loss": "slot_readout", "brier_weight": -0.5, "loss_aggregation": "row_mean"},
            "greater than or equal to 0",
        ),
    ],
)
def test_decision_and_loss_settings_must_agree(sft_config, data, training, match):
    with pytest.raises(ValidationError, match=match):
        sft_config(data=data, training=training)
