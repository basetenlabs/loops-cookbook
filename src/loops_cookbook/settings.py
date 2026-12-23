"""Configuration sections that every recipe shares, for the trained model, compute and output.

Each recipe's ``Config`` combines these sections with its own, and extends one where it
needs more. A setting that both recipes read is therefore declared once, and it is
spelled the same in both TOML files.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal, Protocol, Self

from baseten.loops.models import AdamParams
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.fields import FieldInfo

from loops_cookbook.evidence import JsonValue

logger = logging.getLogger(__name__)


def is_local_path(value: str) -> bool:
    """Return whether a setting that takes a path or a Hugging Face repo ID names a path.

    A path starts with ``.``, ``/`` or ``~``. A repo ID never does, because Hugging Face
    refuses a name that starts with ``.``. Anything else is a repo ID, and
    ``llm.factory.load_tokenizer`` refuses a repo ID that a directory of the same name
    shadows.
    """
    return value.startswith((".", "/", "~"))


# Both recipes declare these settings, each in a section of its own. One `loops` flag
# sets each setting, so the two declarations share one description.
RECIPE_DESCRIPTION = (
    'The recipe this file configures, either "rl" or "sft". `loops` reads it to choose '
    "how to check and train."
)
MAX_SEQ_LEN_DESCRIPTION = (
    "The trainer's token budget for each sequence. RL defaults to the model's own limit. "
    "SFT requires it, so that check can refuse a row longer than this before anything "
    "is provisioned."
)
MAX_STEPS_DESCRIPTION = (
    "The run stops once it has made this many optimizer updates, counting the updates "
    "made before a resume. 0 sets no limit. RL then runs until it is stopped, and SFT "
    "runs every epoch."
)
LEARNING_RATE_DESCRIPTION = (
    "The Adam learning rate. Under SFT's lr_schedule, this is the peak learning rate."
)


# Loops keeps a checkpoint for one hour to ten 365-day years, both inclusive, or indefinitely.
MIN_CHECKPOINT_TTL_SECONDS = 60 * 60
MAX_CHECKPOINT_TTL_SECONDS = 10 * 365 * 24 * 60 * 60


BASE_CHECKPOINT_SOURCES = ("hf://", "s3://", "gs://", "r2://", "cw://", "azure://", "bt://")
"""The prefixes of the base checkpoints that Loops reads, as the Loops SDK documents them."""

LOOPS_CHECKPOINT_PREFIX = "bt://loops:"
"""The prefix of a checkpoint that a Loops run saved. It holds a LoRA adapter, not a base."""


def same_base_checkpoint(first: str | None, second: str | None) -> bool:
    """Return whether two base checkpoint settings name the same checkpoint.

    Loops pins an ``hf://`` checkpoint to a commit when it creates the run, as
    ``hf://<org>/<repo>@<sha>``. A setting that names another revision of the same repo,
    or no revision, still names that checkpoint.
    """
    if first is None or second is None:
        return first == second
    if first.startswith("hf://") and second.startswith("hf://"):
        return first.partition("@")[0] == second.partition("@")[0]
    return first == second


def recorded_base_checkpoint(configured: str | None, recorded: str | None) -> str | None:
    """Return the base checkpoint to continue a run on, which is the one the run recorded.

    ``recorded`` is the checkpoint that the run's manifest names, as Loops pinned it.
    The LoRA weights that the manifest saved were trained on it, so a run that continues
    them must train on it too. An ``hf://`` setting such as ``@main`` may name a newer
    commit by now, so the recorded commit is used instead. A ``configured`` checkpoint
    that names another checkpoint is refused.
    """
    if not same_base_checkpoint(configured, recorded):
        raise ValueError(
            "the checkpoint's weights were trained on "
            + (f"base checkpoint {recorded}" if recorded else "base_model's own weights")
            + ", but [model] base_checkpoint is "
            + (configured or "unset")
            + ". Make the setting match the run, or start a new run"
        )
    if configured != recorded:
        # The setting may name a newer revision on purpose, and the run won't train on it.
        logger.warning(
            "This run continues on base checkpoint %s, which it was trained on, not on "
            "[model] base_checkpoint %s. To train on %s, start a new run",
            recorded,
            configured,
            configured,
        )
    return recorded


def refuse_base_checkpoint_conflicts(model: ModelSettings, compute: ComputeSettings) -> None:
    """Refuse a base checkpoint on capacity that can't train on one.

    The setting lives in ``[model]`` and the capacity in ``[compute]``, so each recipe's
    config checks the pair, and ``check`` refuses it before anything is provisioned.
    """
    if model.base_checkpoint is None:
        return
    if compute.scope == "serverless":
        # Serverless workers all serve base_model's own weights, so a run can't bring
        # a base of its own.
        raise ValueError("base_checkpoint needs a dedicated run")
    if compute.reuse_from_run_id is not None:
        raise ValueError(
            "[model] base_checkpoint cannot be combined with [compute] reuse_from_run_id, "
            "because Loops can't start a reused trainer from a base checkpoint. Remove one "
            "of them"
        )


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


DEDICATED_ONLY: dict[str, JsonValue] = {"dedicated_only": True}
"""Mark a ``[compute]`` setting, through its ``json_schema_extra``, as dedicated only.

Such a setting configures the run's own deployments, and a serverless run has none.
Loops ignores the setting on serverless capacity, so the section refuses any value
other than its default there."""


def is_dedicated_only(info: FieldInfo) -> bool:
    extra = info.json_schema_extra
    return isinstance(extra, dict) and extra.get("dedicated_only") is True


class ModelSettings(Section):
    base_model: str = Field(description="The Loops base model, such as Qwen/Qwen3.6-35B-A3B.")
    tokenizer: str | None = Field(
        default=None,
        min_length=1,
        description="Where the policy's tokenizer loads from. Give a Hugging Face repo "
        "ID, or a local directory that starts with ./, / or ~. A local directory is "
        "relative to this file. The default is base_model. Set it for a model that "
        "Loops serves under a name with no Hugging Face repo. A private repo reads "
        "HF_TOKEN.",
    )
    lora_rank: int = Field(ge=1, description="The LoRA rank of the trained adapter.")
    max_seq_len: int | None = Field(
        default=None,
        ge=1,
        description=MAX_SEQ_LEN_DESCRIPTION,
    )
    renderer: str | None = Field(
        default=None,
        min_length=1,
        description="The renderer factory, written as module:callable. By default the "
        "cookbook uses its own renderer for the models it renders, which "
        "docs/reference/renderers.md lists. For other models, Prime detects the "
        "renderer from the tokenizer.",
    )
    renderer_chat_template_kwargs: dict[str, JsonValue] = Field(
        default_factory=dict[str, JsonValue],
        description="Model-specific renderer options. On the command line, pass them as JSON.",
    )
    base_checkpoint: str | None = Field(
        default=None,
        min_length=1,
        description="A merged checkpoint of base_model to train the LoRA adapter on, in "
        "place of base_model's own weights. Give hf://<org>/<repo>, optionally with "
        "@<revision>. Or give an s3://, gs://, r2://, cw:// or azure:// path, or "
        "bt://<project>@<job_id>/<checkpoint> for a Baseten Training checkpoint. It "
        'needs [compute] scope = "dedicated". Your organization must also have custom base '
        "checkpoints enabled on Loops. base_model still chooses the hardware, and the "
        "tokenizer still loads from tokenizer or base_model.",
    )
    base_checkpoint_secret: str | None = Field(
        default=None,
        min_length=1,
        description="The name of the Baseten team secret that Loops reads base_checkpoint "
        "with. The secret holds a Hugging Face token for hf://, or the store's credentials "
        "for an object store. A bt:// checkpoint takes no secret. When this is unset, Loops "
        "reads an hf:// checkpoint with the team secret hf_access_token, if it exists.",
    )

    @field_validator("base_checkpoint")
    @classmethod
    def _base_checkpoint_source(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if value.startswith(LOOPS_CHECKPOINT_PREFIX):
            raise ValueError(
                f"{value} is a Loops checkpoint, which holds a LoRA adapter. base_checkpoint "
                "takes complete weights, so merge the adapter into base_model first. To "
                "start from the adapter itself, set [training] init_from"
            )
        if not value.startswith(BASE_CHECKPOINT_SOURCES):
            raise ValueError(
                f"{value} is not a base checkpoint that Loops reads. It must start with "
                + ", ".join(BASE_CHECKPOINT_SOURCES)
            )
        return value

    @model_validator(mode="after")
    def _secret_reads_a_checkpoint(self) -> Self:
        secret, checkpoint = self.base_checkpoint_secret, self.base_checkpoint
        if secret is not None and checkpoint is None:
            raise ValueError(
                "Loops reads base_checkpoint with base_checkpoint_secret, so set base_checkpoint"
            )
        if secret is not None and checkpoint is not None and checkpoint.startswith("bt://"):
            raise ValueError(
                "Loops reads a bt:// base_checkpoint without a secret, so remove "
                "base_checkpoint_secret"
            )
        return self

    @field_validator("tokenizer")
    @classmethod
    def _local_tokenizer_is_a_directory(cls, value: str | None) -> str | None:
        if value is not None and is_local_path(value) and not Path(value).expanduser().is_dir():
            raise ValueError(
                f"{value} is not a directory. A local tokenizer is a directory of "
                "tokenizer files, and a Hugging Face repo ID does not start with ., / or ~"
            )
        return value

    @property
    def tokenizer_source(self) -> str:
        """Where the policy's tokenizer loads from, which is ``tokenizer`` or else ``base_model``."""
        return self.tokenizer or self.base_model


class ComputeSettings(Section):
    scope: Literal["serverless", "dedicated"] = Field(
        description="Where the run's trainer, samplers and evals run. serverless uses "
        "Loops' shared capacity and bills for tokens. If that capacity cannot serve the "
        "model or the configuration, creating the run fails. dedicated gives the run "
        "deployments of its own, which bill for GPU time until the run is deactivated."
    )
    spot_job: bool = Field(
        default=False,
        description="Run on Loops spot capacity. Your organization needs spot capacity "
        "enabled. docs/reference/failures.md says what spot capacity can do to a run.",
    )
    reuse_from_run_id: str | None = Field(
        default=None,
        min_length=1,
        description="Reuse a prior run's warm pods, with fresh LoRA adapters. It does "
        "not restore a checkpoint.",
        json_schema_extra=DEDICATED_ONLY,
    )
    keep_run: bool = Field(
        default=True,
        description="Leave the Loops run up when the process exits. A dedicated run "
        "bills until you deactivate it with loops deactivate, and a later dedicated "
        "run can start warm on it through reuse_from_run_id. A serverless run holds a "
        "workspace slot. false deactivates the run on exit, and its checkpoints stay.",
    )
    trainer_replicas: int = Field(
        default=1,
        ge=1,
        description="The number of parallel copies of the trainer. More copies raise "
        "update throughput and use proportionally more GPUs. Any value above 1 always "
        "provisions fresh capacity.",
        json_schema_extra=DEDICATED_ONLY,
    )

    @model_validator(mode="after")
    def _reuse_needs_one_trainer(self) -> Self:
        # Loops ignores reuse for more than one trainer replica, so say so before the
        # run pays for fresh capacity.
        if self.reuse_from_run_id is not None and self.trainer_replicas > 1:
            raise ValueError(
                f"reuse_from_run_id cannot be combined with trainer_replicas="
                f"{self.trainer_replicas}, because Loops provisions fresh capacity for "
                "more than one trainer replica"
            )
        return self

    @model_validator(mode="after")
    def _dedicated_settings_need_dedicated(self) -> Self:
        # Compare values rather than ask whether a setting was written. A saved config
        # writes every default, and it must load back as the config it saved.
        if self.scope == "serverless":
            named = [
                name
                for name, info in type(self).model_fields.items()
                if is_dedicated_only(info)
                and getattr(self, name) != info.get_default(call_default_factory=True)
            ]
            if named:
                raise ValueError(
                    f"{', '.join(named)} configure the run's own deployments, and a "
                    'serverless run has none. Remove them, or set scope = "dedicated"'
                )
        return self


class OutputSettings(Section):
    run_name: str = Field(
        min_length=1,
        description="The prefix for the run directory and the Loops run name. It is "
        "required so that two configs in one output_dir do not share run directories. "
        "`loops run --resume` takes the latest run directory with this name.",
    )
    output_dir: str = Field(
        default="runs", description="The directory where run directories are created."
    )
    wandb_project: str | None = Field(
        default=None,
        # This is W&B's own limit. A longer name fails `wandb.init`, and with it the
        # mirror, but only once the run is training.
        max_length=128,
        description="Mirror metrics to this W&B project. The mirror is best effort.",
    )
    console: Literal["auto", "plain", "rich"] = Field(
        default="auto",
        description="The terminal output style. auto gives coloured logs, plus a live "
        "progress region where the recipe has one, when the log stream is a terminal "
        "and the console extra is installed. Otherwise auto gives plain output. "
        "Redirected output is always plain, so a captured log never contains control "
        "characters.",
    )
    trainer_checkpoint_every: int = Field(
        ge=0,
        description="Save resumable trainer state every N updates. 0 turns this off. "
        "The last update is always saved. That is the update at max_steps, or the last "
        "update of a run that ends any other way, saved on the way out within a bounded "
        "time and on a best-effort basis.",
    )
    sampler_checkpoint_every: int = Field(
        ge=0,
        description="Stage servable adapter weights every N updates. 0 turns this off. "
        "The update at max_steps is always saved.",
    )
    checkpoint_ttl_seconds: int = Field(
        ge=0,
        description="Set how long Loops keeps trainer state and sampler weights saved for "
        "evaluation, in seconds. This setting does not apply to weight syncs during RL. "
        "Set it to 0 to use your organization's checkpoint expiry policy. "
        f"Any other value must be at least {MIN_CHECKPOINT_TTL_SECONDS}, "
        f"which is one hour, and at most {MAX_CHECKPOINT_TTL_SECONDS}, which is ten 365-day "
        "years. Loops refuses to save a checkpoint with a retention outside that range.",
    )

    @field_validator("checkpoint_ttl_seconds")
    @classmethod
    def _ttl_is_one_loops_accepts(cls, value: int) -> int:
        # Loops checks this value only when it saves the first checkpoint, which can be
        # deep into a run.
        if value and not MIN_CHECKPOINT_TTL_SECONDS <= value <= MAX_CHECKPOINT_TTL_SECONDS:
            raise ValueError(
                f"{value} is outside the range Loops accepts. Set it to 0 to use "
                "your organization's checkpoint expiry policy, or to a value from "
                f"{MIN_CHECKPOINT_TTL_SECONDS}, which is one hour, to "
                f"{MAX_CHECKPOINT_TTL_SECONDS}, which is ten years."
            )
        return value

    @property
    def checkpoint_ttl(self) -> int | None:
        """Return the requested retention or ``None`` to use the organization's policy."""
        return self.checkpoint_ttl_seconds or None


class TrainingSettings(Section):
    """The ``[training]`` settings that every recipe has. Each recipe extends them with its own."""

    seed: int | None = Field(
        default=None,
        description="The Loops trainer's random seed. When it is unset, Loops chooses one.",
    )
    max_steps: int = Field(ge=0, description=MAX_STEPS_DESCRIPTION)
    learning_rate: float = Field(gt=0, description=LEARNING_RATE_DESCRIPTION)
    grad_clip_norm: float | None = Field(
        default=None,
        ge=0,
        description="The gradient norm to clip at. 0 turns clipping off. When it is "
        "unset, the Loops SDK's default applies.",
    )
    adam_epsilon: float | None = Field(
        default=None,
        gt=0,
        description="Adam's epsilon. When it is unset, the Loops SDK's default applies.",
    )
    adam_beta1: float | None = Field(
        default=None,
        ge=0,
        lt=1,
        description="Adam's beta1. When it is unset, the Loops SDK's default applies.",
    )
    adam_beta2: float | None = Field(
        default=None,
        ge=0,
        lt=1,
        description="Adam's beta2. When it is unset, the Loops SDK's default applies.",
    )
    weight_decay: float | None = Field(
        default=None,
        ge=0,
        description="Adam's weight decay. When it is unset, the Loops SDK's default applies.",
    )
    resume_from: str | None = Field(
        default=None,
        description="The run to resume. Give a checkpoints/step-N.json manifest from a "
        "prior run, or that run's directory, which resumes from the manifest the run "
        "wrote last. For SFT, the prior run must have trained the same data. The path "
        "is relative to this config file, or to the shell's directory when it is passed "
        "as a command-line flag.",
    )
    init_from: str | None = Field(
        default=None,
        description="The Loops trainer weights that a fresh run starts from, such as "
        "bt://loops:<run>/weights/step-N. The run loads the LoRA adapter with fresh Adam "
        "moments. The run's steps count from 0, and the trainer's policy version "
        "continues from the checkpoint's. The checkpoint must have the same base model "
        "and LoRA rank. A resume ignores this setting, because the resumed state "
        "already holds those weights.",
    )
    init_from_optimizer: bool = Field(
        default=False,
        description="Also load the optimizer state of init_from, meaning the Adam "
        "moments and step. The run then continues the source run's optimizer under "
        "this run's config. The moments reflect the source run's gradient scale. From a "
        "checkpoint saved without them, Loops loads only the weights. This setting "
        "requires init_from, and a resume ignores it.",
    )

    @property
    def step_limit(self) -> int | None:
        """The number of updates this run makes. ``None`` means no limit."""
        return self.max_steps or None

    def adam_params(self, learning_rate: float) -> AdamParams:
        """Build the optimizer step's settings from those set here and the Loops SDK's defaults."""
        named = {
            "grad_clip_norm": self.grad_clip_norm,
            "eps": self.adam_epsilon,
            "beta1": self.adam_beta1,
            "beta2": self.adam_beta2,
            "weight_decay": self.weight_decay,
        }
        return AdamParams(
            learning_rate=learning_rate,
            **{name: value for name, value in named.items() if value is not None},
        )

    @model_validator(mode="after")
    def _optimizer_needs_weights(self) -> Self:
        if self.init_from_optimizer and not self.init_from:
            raise ValueError(
                "init_from_optimizer loads the optimizer state of init_from, so set init_from"
            )
        return self


class RunConfig(Protocol):
    """The sections that every recipe's config has, which ``loops`` reads for any recipe."""

    @property
    def output(self) -> OutputSettings: ...

    @property
    def training(self) -> TrainingSettings: ...
