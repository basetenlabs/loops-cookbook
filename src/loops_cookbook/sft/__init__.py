"""Supervised fine-tuning (SFT) on fixed data, which trains a LoRA adapter on Loops.

This package holds the core, which is the data contracts, the rule that picks the
targets, and the run. ``sft.cli`` and ``sft.recipe`` are the composition roots that
wire the core to Loops and telemetry. Import them from there.
"""

from loops_cookbook.sft.config import Config
from loops_cookbook.sft.data import (
    ChatExample,
    ChoiceQuestion,
    DatasetError,
    DecisionExample,
    NoulCriteria,
    NoulQuestion,
    ScoreQuestion,
    TokenExample,
    load_dataset,
    load_rows,
)
from loops_cookbook.sft.decision import (
    DecisionPrompt,
    DecisionRenderer,
    DecisionSequence,
    QevDecisionRenderer,
    build_decision_renderer,
    qev_decision_renderer,
    supervise_decision,
)
from loops_cookbook.sft.run import Outcome, Run, build_renderer
from loops_cookbook.sft.sequences import Refused, SupervisedSequence, supervise
from loops_cookbook.sft.trainer import Score, score_readouts

__all__ = [
    "ChatExample",
    "ChoiceQuestion",
    "Config",
    "DatasetError",
    "DecisionExample",
    "DecisionPrompt",
    "DecisionRenderer",
    "DecisionSequence",
    "NoulCriteria",
    "NoulQuestion",
    "Outcome",
    "QevDecisionRenderer",
    "Refused",
    "Run",
    "Score",
    "ScoreQuestion",
    "SupervisedSequence",
    "TokenExample",
    "build_decision_renderer",
    "build_renderer",
    "load_dataset",
    "load_rows",
    "qev_decision_renderer",
    "score_readouts",
    "supervise",
    "supervise_decision",
]
