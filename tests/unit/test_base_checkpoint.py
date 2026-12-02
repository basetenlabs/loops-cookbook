"""``[model] base_checkpoint``: the merged checkpoints a config may start a run from, the
team secret Loops reads one with, and the settings Loops refuses beside it."""

from __future__ import annotations

import logging

import pytest
from pydantic import ValidationError
from support.configs import MINIMAL, SFT_MINIMAL, merged

from loops_cookbook.rl.config import Config as RlConfig
from loops_cookbook.settings import recorded_base_checkpoint
from loops_cookbook.sft.config import Config as SftConfig

RECIPES = {"rl": (RlConfig, MINIMAL), "sft": (SftConfig, SFT_MINIMAL)}


def config(recipe: str, model=None, compute=None):
    """The recipe's minimal config with ``model`` and ``compute`` settings added.

    The compute scope is dedicated unless ``compute`` names another."""
    model_class, minimal = RECIPES[recipe]
    return model_class.model_validate(
        merged(
            minimal, {"model": model or {}, "compute": {"scope": "dedicated", **(compute or {})}}
        )
    )


@pytest.mark.parametrize("recipe", RECIPES)
@pytest.mark.parametrize(
    ("checkpoint", "secret"),
    [
        ("hf://acme/qwen3-8b-sft-merged@main", "hf_read_qwen3_sft"),
        ("hf://acme/qwen3-8b-sft-merged", None),
        ("s3://acme-weights/qwen3-8b-sft-merged/", "aws_weights"),
        ("bt://sft-project@abc123/checkpoint-500", None),
    ],
    ids=["hf with a secret", "hf on hf_access_token", "object store", "training job"],
)
def test_a_config_names_a_merged_checkpoint_and_the_secret_that_reads_it(
    recipe, checkpoint, secret
):
    model = config(recipe, {"base_checkpoint": checkpoint, "base_checkpoint_secret": secret}).model
    assert (model.base_checkpoint, model.base_checkpoint_secret) == (checkpoint, secret)


@pytest.mark.parametrize("recipe", RECIPES)
@pytest.mark.parametrize(
    ("model", "refusal"),
    [
        (
            {"base_checkpoint": "bt://loops:run-1/weights/step-9"},
            "is a Loops checkpoint, which holds a LoRA adapter",
        ),
        (
            {"base_checkpoint": "acme/qwen3-8b-sft-merged"},
            "is not a base checkpoint that Loops reads. It must start with hf://",
        ),
        ({"base_checkpoint_secret": "hf_read"}, "so set base_checkpoint"),
        (
            {
                "base_checkpoint": "bt://sft-project@abc123/checkpoint-500",
                "base_checkpoint_secret": "x",
            },
            "reads a bt:// base_checkpoint without a secret",
        ),
    ],
    ids=["loops adapter", "bare repo id", "secret alone", "secret for bt://"],
)
def test_a_base_checkpoint_loops_cannot_read_is_refused(recipe, model, refusal):
    with pytest.raises(ValidationError, match=refusal):
        config(recipe, model)


@pytest.mark.parametrize("recipe", RECIPES)
def test_a_base_checkpoint_cannot_start_on_a_reused_trainer(recipe):
    with pytest.raises(ValidationError, match="cannot be combined with \\[compute\\] reuse"):
        config(
            recipe,
            {"base_checkpoint": "hf://acme/qwen3-8b-sft-merged"},
            {"scope": "dedicated", "reuse_from_run_id": "warm-run"},
        )


@pytest.mark.parametrize("recipe", RECIPES)
def test_a_base_checkpoint_needs_a_dedicated_run(recipe):
    """Serverless workers all serve base_model's own weights."""
    with pytest.raises(ValidationError, match="base_checkpoint needs a dedicated run"):
        config(
            recipe, {"base_checkpoint": "hf://acme/qwen3-8b-sft-merged"}, {"scope": "serverless"}
        )


@pytest.mark.parametrize(
    ("configured", "warned"),
    [
        ("hf://acme/merged@0a1b2c3", False),
        ("hf://acme/merged@main", True),
        ("hf://acme/merged@v2", True),
    ],
    ids=["the pinned commit", "a branch", "another tag"],
)
def test_a_resume_says_when_it_stays_on_the_pinned_commit_and_not_the_setting(
    caplog, configured, warned
):
    """A setting that names a newer revision on purpose does not move the run onto it."""
    pinned = "hf://acme/merged@0a1b2c3"
    with caplog.at_level(logging.WARNING, logger="loops_cookbook.settings"):
        assert recorded_base_checkpoint(configured, pinned) == pinned
    assert bool(caplog.records) is warned
    if warned:
        assert f"continues on base checkpoint {pinned}" in caplog.text
        assert f"To train on {configured}, start a new run" in caplog.text
