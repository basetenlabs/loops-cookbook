"""Decision model rendering, padding, scoring, trainer transport and end-to-end SFT runs."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import random
from pathlib import Path

import numpy as np
import pytest
from baseten.loops.models import ForwardBackwardOutput, TensorData
from baseten.loops_wire_types import ForwardBackwardPayload
from support.fakes import Future

from loops_cookbook.sft import (
    DecisionExample,
    DecisionPrompt,
    QevDecisionRenderer,
    build_decision_renderer,
    qev_decision_renderer,
)
from loops_cookbook.sft.decision import (
    DECISION_RENDERERS,
    MAX_SLOTS,
    NOT_ONE_TOKEN,
    SLOT_LABELS,
    SYSTEM_PROMPT,
    decision_digest,
    pad_decision_batch,
    render_decision_batch,
)
from loops_cookbook.sft.recipe import check
from loops_cookbook.sft.run import Manifest, Run
from loops_cookbook.sft.trainer import (
    Score,
    Trainer,
    Update,
    expected_calibration_error,
    score_decision,
    score_readouts,
)


class FakeFastTokenizer:
    """Deterministic character/label fast tokenizer with exact character offset mappings.

    Assigns every entry of ``SLOT_LABELS`` a single unique token ID, matching Gemma 4's
    slot vocabulary so ``QevDecisionRenderer`` can be exercised offline.
    """

    is_fast = True

    def __init__(self, *, missing_single_letter: str | None = None) -> None:
        self._label_to_id: dict[str, int] = {}
        self._id_to_text: dict[int, str] = {}
        next_id = 1000
        for label in SLOT_LABELS:
            if label == missing_single_letter:
                continue
            self._label_to_id[label] = next_id
            self._id_to_text[next_id] = label
            next_id += 1
        self._missing = missing_single_letter
        self.template_calls: list[dict[str, object]] = []

    def apply_chat_template(
        self, messages, *, tokenize=False, add_generation_prompt=True, **kwargs
    ):
        assert not tokenize
        self.template_calls.append(kwargs)
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "".join(parts)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        if text in self._label_to_id:
            return [self._label_to_id[text]]
        if text == self._missing:
            return [1, 2]
        return [ord(ch) for ch in text]

    def decode(self, ids, *, skip_special_tokens: bool = False) -> str:
        return "".join(self._id_to_text.get(int(tok), chr(int(tok))) for tok in ids)

    def __call__(self, text: str, *, add_special_tokens=False, return_offsets_mapping=True):
        ids = [ord(ch) for ch in text]
        offsets = [(index, index + 1) for index in range(len(text))]
        return {"input_ids": ids, "offset_mapping": offsets}


def _choice_row(
    state="have a good day, bye",
    *,
    options=("goodbye", "greeting", "thanks"),
    target=None,
    instructions="Which intent?",
):
    return {
        "state": state,
        "question": {
            "type": "choice",
            "instructions": instructions,
            "criteria": {opt: f"desc for {opt}" for opt in options},
        },
        "target": target or {options[0]: 0.8, options[1]: 0.2},
    }


def _noul_row(state="The order was refunded.", target=None):
    return {
        "state": state,
        "question": {
            "type": "noul",
            "instructions": "Was the order refunded?",
            "criteria": {"true": "Refunded", "false": "Not refunded"},
        },
        "target": target or {"yes": 0.9, "no": 0.1},
    }


def _score_row(state="minor typo", target=None):
    return {
        "state": state,
        "question": {
            "type": "score",
            "instructions": "Severity?",
            "criteria": ["low", "medium", "high"],
        },
        "target": target or {"0": 0.7, "1": 0.3},
    }


def _decision_config(sft_config, tmp_path, rows, validation=None, **overrides):
    data = {
        "format": "decision",
        **overrides.pop("data", {}),
    }
    training = {
        "loss": "slot_readout",
        "brier_weight": 1.0,
        "loss_aggregation": "row_mean",
        "batch_size": 2,
        "epochs": 2,
        "learning_rate": 1e-4,
        "lr_schedule": "constant",
        "warmup_steps": 0,
        **overrides.pop("training", {}),
    }
    model = {
        "base_model": "baselabs/groundhog-1",
        "max_seq_len": 2048,
        **overrides.pop("model", {}),
    }
    return sft_config(
        rows=rows,
        validation=validation,
        data=data,
        training=training,
        model=model,
        **overrides,
    )


# --- QevDecisionRenderer & renderer selection -----------------------------------------


def test_qev_slot_labels_skip_multi_token_pairs():
    assert len(SLOT_LABELS) == MAX_SLOTS == 256
    assert SLOT_LABELS[:26] == tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert not (set(SLOT_LABELS) & NOT_ONE_TOKEN)
    assert len(NOT_ONE_TOKEN) == 25


def test_qev_renderer_formats_choice_noul_score_and_prefix_boundary():
    tokenizer = FakeFastTokenizer()
    renderer = QevDecisionRenderer(tokenizer)

    for raw, header, expected_labels in [
        (_choice_row(), "Question: Which intent?", ("goodbye", "greeting", "thanks")),
        (_noul_row(), "Question: Was the order refunded?", ("yes", "no")),
        (_score_row(), "Rate the state: Severity?", ("0", "1", "2")),
    ]:
        example = DecisionExample.model_validate(raw)
        prompt = renderer.render(example, rng=None)
        assert prompt.labels == expected_labels
        assert prompt.slot_ids == renderer.slot_ids[: len(expected_labels)]
        assert prompt.prefix_len is not None

        prefix_text = renderer.detokenize(prompt.input_ids[: prompt.prefix_len])
        suffix_text = renderer.detokenize(prompt.input_ids[prompt.prefix_len :])
        assert SYSTEM_PROMPT in prefix_text
        assert prefix_text.endswith("</state>\n\n")
        assert suffix_text.startswith(header)
        assert "Options:\nA." in suffix_text
        assert "Answer with one letter:" in suffix_text
        assert suffix_text.endswith("</user><assistant>")

    assert all(call == {"enable_thinking": False} for call in tokenizer.template_calls)


def test_qev_renderer_shuffles_options_and_compacts_json_state_deterministically():
    tokenizer = FakeFastTokenizer()
    renderer = QevDecisionRenderer(tokenizer)
    example = DecisionExample.model_validate(
        _choice_row(
            state={"k": 1, "nested": [1, 2]},
            options=("a", "b", "c", "d", "e", "f"),
            target={"a": 0.5, "b": 0.3, "c": 0.2},
        )
    )
    canonical = renderer.render(example, rng=None)
    assert '\n  "k": 1' in renderer.detokenize(canonical.input_ids)

    seen_orders = set()
    seen_compact = set()
    for seed in range(20):
        first = renderer.render(example, rng=random.Random(seed))
        second = renderer.render(example, rng=random.Random(seed))
        assert first == second
        # Permuted labels and targets must keep the exact same label -> probability mapping.
        by_label = dict(zip(first.labels, first.target, strict=True))
        assert by_label == pytest.approx(dict(zip(canonical.labels, canonical.target, strict=True)))
        seen_orders.add(first.labels)
        seen_compact.add('{"k":1,"nested":[1,2]}' in renderer.detokenize(first.input_ids))

    assert len(seen_orders) > 1
    assert seen_compact == {True, False}


def test_qev_renderer_keeps_score_levels_in_ordinal_order_during_training():
    tokenizer = FakeFastTokenizer()
    renderer = QevDecisionRenderer(tokenizer)
    example = DecisionExample.model_validate(
        {
            "state": {"k": 1, "nested": [1, 2]},
            "question": {
                "type": "score",
                "instructions": "Rate quality.",
                "criteria": ["poor", "fair", "good", "great", "excellent"],
            },
            "target": {"0": 0.05, "1": 0.1, "2": 0.2, "3": 0.4, "4": 0.25},
        }
    )
    canonical = renderer.render(example, rng=None)

    seen_compact = set()
    for seed in range(20):
        rendered = renderer.render(example, rng=random.Random(seed))
        assert rendered.labels == ("0", "1", "2", "3", "4")
        assert rendered.target == canonical.target
        seen_compact.add('{"k":1,"nested":[1,2]}' in renderer.detokenize(rendered.input_ids))

    # Ordinal level order is preserved, while state serialization still augments.
    assert seen_compact == {True, False}


def test_qev_renderer_respects_fixed_order_in_metadata():
    tokenizer = FakeFastTokenizer()
    renderer = QevDecisionRenderer(tokenizer)
    fixed = DecisionExample.model_validate(
        {
            **_choice_row(
                state={"k": 1, "nested": [1, 2]},
                options=("a", "b", "c", "d", "i_dont_know"),
                target={"a": 0.5, "b": 0.3, "i_dont_know": 0.2},
            ),
            "metadata": {"fixed_order": True},
        }
    )
    canonical = renderer.render(fixed, rng=None)

    for seed in range(20):
        assert renderer.render(fixed, rng=random.Random(seed)) == canonical

    # False does not disable shuffling.
    unfixed = DecisionExample.model_validate(
        {
            **_choice_row(
                state={"k": 1, "nested": [1, 2]},
                options=("a", "b", "c", "d", "e"),
                target={"a": 0.5, "b": 0.5},
            ),
            "metadata": {"fixed_order": False},
        }
    )
    seen = {renderer.render(unfixed, rng=random.Random(seed)).labels for seed in range(20)}
    assert len(seen) > 1


def test_qev_renderer_refuses_slow_tokenizer_or_split_single_letter():
    class SlowTokenizer:
        is_fast = False

    with pytest.raises(ValueError, match="fast tokenizer"):
        QevDecisionRenderer(SlowTokenizer())

    with pytest.raises(ValueError, match="single round-trip token"):
        QevDecisionRenderer(FakeFastTokenizer(missing_single_letter="Q"))


def test_build_decision_renderer_auto_selects_baselabs_and_refuses_unknown(sft_config, tmp_path):
    for model_name in DECISION_RENDERERS:
        cfg = _decision_config(
            sft_config, tmp_path, [_noul_row()], model={"base_model": model_name.upper()}
        )
        renderer = build_decision_renderer(cfg, load=lambda _: FakeFastTokenizer())
        assert isinstance(renderer, QevDecisionRenderer)

    unknown = _decision_config(
        sft_config, tmp_path, [_noul_row()], model={"base_model": "org/custom-model"}
    )
    with pytest.raises(ValueError, match="loops_cookbook.sft:qev_decision_renderer"):
        build_decision_renderer(unknown, load=lambda _: FakeFastTokenizer())

    explicit = _decision_config(
        sft_config,
        tmp_path,
        [_noul_row()],
        model={
            "base_model": "org/custom-model",
            "renderer": "loops_cookbook.sft:qev_decision_renderer",
        },
    )
    assert isinstance(
        build_decision_renderer(explicit, load=lambda _: FakeFastTokenizer()),
        QevDecisionRenderer,
    )


# --- Batch padding & wire contract ----------------------------------------------------


def test_pad_decision_batch_pads_mixed_widths_and_serializes_for_wire_types():
    p_two = DecisionPrompt(
        input_ids=(1, 2, 3, 4),
        slot_ids=(1000, 1001),
        target=(0.8, 0.2),
        labels=("yes", "no"),
        prefix_len=2,
    )
    p_four = DecisionPrompt(
        input_ids=(1, 2, 3, 4, 5),
        slot_ids=(1000, 1001, 1002, 1003),
        target=(0.1, 0.2, 0.3, 0.4),
        labels=("a", "b", "c", "d"),
        prefix_len=3,
    )
    datums = pad_decision_batch([p_two, p_four])
    assert len(datums) == 2

    t0 = datums[0].loss_fn_inputs["target_tokens"]
    w0 = datums[0].loss_fn_inputs["weights"]
    assert t0.shape == [1, 4]
    assert list(t0.data) == [1000, 1001, -100, -100]
    assert w0.shape == [1, 4]
    assert list(w0.data) == pytest.approx([0.8, 0.2, 0.0, 0.0])
    assert datums[0].loss_fn_inputs["decision_prefix_len"].shape == []
    assert list(datums[0].loss_fn_inputs["decision_prefix_len"].data) == [2]
    assert list(datums[1].loss_fn_inputs["decision_prefix_len"].data) == [3]

    # Verify baseten-loops-wire-types accepts the exact slot_readout wire payload.
    payload = ForwardBackwardPayload(
        data=datums,
        loss_fn="slot_readout",
        loss_fn_config={"brier_weight": 1.0, "skip_token_normalization": False},
    )
    dumped = json.loads(payload.model_dump_json())
    assert dumped["loss_fn"] == "slot_readout"
    assert dumped["loss_fn_config"] == {
        "brier_weight": 1.0,
        "skip_token_normalization": False,
    }


# --- Scoring & calibration ------------------------------------------------------------


def _fb_output(*slot_logprobs, metrics=None):
    return ForwardBackwardOutput(
        loss_fn_outputs=[
            {"logprobs": TensorData(data=list(values), dtype="float32", shape=[len(values)])}
            for values in slot_logprobs
        ],
        metrics=metrics or {},
    )


def test_score_decision_masks_padded_zeroes_and_computes_ce_brier_acc_and_ece():
    # Two rows padded to width 3; row 0 has 2 valid slots and 1 padded slot whose Loops
    # wire output is 0.0 (NOT NaN). Masking must exclude that 0.0 before log-softmax.
    p0 = DecisionPrompt(
        input_ids=(1, 2, 3),
        slot_ids=(10, 11),
        target=(0.8, 0.2),
        labels=("yes", "no"),
        prefix_len=1,
    )
    p1 = DecisionPrompt(
        input_ids=(1, 2, 3, 4),
        slot_ids=(10, 11, 12),
        target=(0.0, 1.0, 0.0),
        labels=("a", "b", "c"),
        prefix_len=2,
    )
    datums = pad_decision_batch([p0, p1])

    # Row 0 valid logits: [log(0.75), log(0.25)], padded slot returns 0.0.
    # Row 1 valid logits (unnormalized by +5.0): [5.0, 5.0, 5.0] -> uniform [1/3, 1/3, 1/3]
    # Shift row 1 slightly so argmax is slot 0 (wrong) with prob 0.6, others 0.2, 0.2.
    lp0 = [math.log(0.75), math.log(0.25), 0.0]
    lp1 = [math.log(0.6) + 5.0, math.log(0.2) + 5.0, math.log(0.2) + 5.0]

    measured = score_decision(datums, _fb_output(lp0, lp1), brier_weight=1.0, with_ece=True)

    ce0 = -(0.8 * math.log(0.75) + 0.2 * math.log(0.25))
    brier0 = (0.75 - 0.8) ** 2 + (0.25 - 0.2) ** 2
    ce1 = -math.log(0.2)
    brier1 = (0.6 - 0.0) ** 2 + (0.2 - 1.0) ** 2 + (0.2 - 0.0) ** 2

    expected_nll = 0.5 * (ce0 + ce1)
    expected_brier = 0.5 * (brier0 + brier1)
    assert measured.trained_tokens == 2
    assert measured.nll == pytest.approx(expected_nll, rel=1e-5)
    assert measured.brier == pytest.approx(expected_brier, rel=1e-5)
    assert measured.loss == pytest.approx(expected_nll + expected_brier, rel=1e-5)
    assert measured.accuracy == pytest.approx(0.5)
    # Row 0: conf 0.75, correct 1.0 (bin 7); Row 1: conf 0.6, correct 0.0 (bin 6).
    expected_ece = 0.5 * abs(1.0 - 0.75) + 0.5 * abs(0.0 - 0.6)
    assert measured.ece == pytest.approx(expected_ece, rel=1e-5)


def test_a_sampler_readout_scores_the_same_as_the_trainer_output_for_the_same_rows():
    # A sampler reports full-vocabulary logprobs, so its option logprobs do not sum to 1.
    # Scoring them must give the trainer's numbers for the same option distribution.
    prompts = [
        DecisionPrompt(
            input_ids=(1, 2, 3),
            slot_ids=(10, 11),
            target=(0.8, 0.2),
            labels=("yes", "no"),
            prefix_len=1,
        ),
        DecisionPrompt(
            input_ids=(1, 2, 3, 4),
            slot_ids=(10, 11, 12),
            target=(0.0, 1.0, 0.0),
            labels=("a", "b", "c"),
            prefix_len=2,
        ),
    ]
    trainer_lp = (
        [math.log(0.75), math.log(0.25), 0.0],
        [math.log(0.6), math.log(0.3), math.log(0.1)],
    )
    trained = score_decision(
        pad_decision_batch(prompts), _fb_output(*trainer_lp), brier_weight=1.0, with_ece=True
    )

    sampler_lp = [
        np.array([math.log(0.75 * 0.4), math.log(0.25 * 0.4)]),
        np.array([math.log(0.6 * 0.9), math.log(0.3 * 0.9), math.log(0.1 * 0.9)]),
    ]
    served = score_readouts(
        [(lp, np.array(p.target)) for lp, p in zip(sampler_lp, prompts, strict=True)],
        brier_weight=1.0,
        with_ece=True,
    )

    assert dataclasses.astuple(served) == pytest.approx(dataclasses.astuple(trained))


def test_score_decision_refuses_non_finite_valid_slot_logprob():
    prompt = DecisionPrompt(
        input_ids=(1, 2, 3),
        slot_ids=(10, 11),
        target=(1.0, 0.0),
        labels=("yes", "no"),
        prefix_len=1,
    )
    datums = pad_decision_batch([prompt])
    with pytest.raises(RuntimeError, match="no finite logprob"):
        score_decision(datums, _fb_output([None, -1.0]), brier_weight=1.0)


@pytest.mark.parametrize("logprob", [-np.inf, np.nan])
def test_a_readout_with_a_non_finite_option_logprob_is_refused(logprob):
    readout = (np.array([logprob, -1.0]), np.array([1.0, 0.0]))
    with pytest.raises(RuntimeError, match="no finite logprob"):
        score_readouts([readout], brier_weight=1.0, with_ece=True)


def test_expected_calibration_error_handles_perfect_calibration_and_boundary_one():
    assert expected_calibration_error([1.0, 1.0], [1.0, 1.0]) == 0.0
    assert expected_calibration_error([], []) == 0.0


# --- Trainer transport for slot_readout -----------------------------------------------


class FakeDecisionClient:
    def __init__(self):
        self.calls = []
        self.policy_version = 0

    def _make_output(self, datums):
        outputs = []
        for datum in datums:
            targets = np.asarray(datum.loss_fn_inputs["target_tokens"].data, dtype=np.int64)
            width = len(targets)
            vals = [-math.log(2.0) if t != -100 else 0.0 for t in targets]
            outputs.append({"logprobs": TensorData(data=vals, dtype="float32", shape=[width])})
        return ForwardBackwardOutput(
            loss_fn_outputs=outputs,
            metrics={"skip_token_normalization": 0.0},
        )

    async def forward_backward_async(self, datums, loss_fn, loss_fn_config=None):
        self.calls.append(("forward_backward", loss_fn, loss_fn_config, len(datums)))
        return Future(self._make_output(datums))

    async def forward_async(self, datums, loss_fn, loss_fn_config=None):
        self.calls.append(("forward", loss_fn, loss_fn_config, len(datums)))
        return Future(self._make_output(datums))

    async def optim_step_async(self, params):
        self.policy_version += 1
        self.calls.append(("optim_step", params))
        return Future(
            type("Result", (), {"metrics": {"grad_norm": 0.5, "step": self.policy_version}})()
        )


async def test_decision_trainer_sends_slot_readout_and_scores_brier_and_ece(sft_config, tmp_path):
    cfg = _decision_config(sft_config, tmp_path, [_noul_row(), _choice_row()])
    trainer = Trainer(cfg)
    trainer.client = client = FakeDecisionClient()

    renderer = qev_decision_renderer(FakeFastTokenizer(), {})
    prompts = [
        renderer.render(DecisionExample.model_validate(_noul_row())),
        renderer.render(DecisionExample.model_validate(_choice_row())),
    ]
    datums = pad_decision_batch(prompts)

    update = await trainer.update(0, datums, learning_rate=1e-4)
    assert client.calls[0] == (
        "forward_backward",
        "slot_readout",
        {"brier_weight": 1.0, "skip_token_normalization": False},
        2,
    )
    assert client.calls[1][0] == "optim_step"
    assert update.score.brier is not None
    assert update.score.loss == pytest.approx(update.score.nll + update.score.brier)
    assert update.score.ece is None

    val_score = await trainer.evaluate(datums)
    assert client.calls[2] == (
        "forward",
        "slot_readout",
        {"brier_weight": 1.0, "skip_token_normalization": False},
        2,
    )
    assert val_score.ece is not None


# --- End-to-end Run, augmentation, resume contract, and `loops check` preview ---------


class RecordingDecisionTrainer:
    """Offline TrainerPort capturing every decision batch for end-to-end Run tests."""

    run_id = None
    base_checkpoint = None

    def __init__(self, *, keep_state_every: int = 1):
        self.keep_state_every = keep_state_every
        self.train_batches: list[tuple[int, list]] = []
        self.val_batches: list[list] = []
        self.closed = False

    async def start(self) -> None:
        pass

    async def update(self, step: int, datums, learning_rate: float) -> Update:
        self.train_batches.append((step, list(datums)))
        return Update(
            step=step,
            sequences=len(datums),
            tokens=sum(d.model_input.length for d in datums),
            score=Score(nll=0.5, trained_tokens=len(datums), brier=0.1, loss=0.6, accuracy=0.75),
            learning_rate=learning_rate,
            seconds=0.1,
        )

    async def evaluate(self, datums) -> Score:
        self.val_batches.append(list(datums))
        return Score(
            nll=0.4, trained_tokens=len(datums), brier=0.08, loss=0.48, accuracy=0.8, ece=0.05
        )

    async def checkpoint(self, step: int, *, final: bool = False):
        if final or (self.keep_state_every and (step + 1) % self.keep_state_every == 0):
            return f"step-{step}", f"bt://loops:test/state/step-{step}"
        return None, None

    async def checkpoint_state_only(self, step: int):
        return f"bt://loops:test/state/step-{step}"

    async def run_ended(self):
        return None

    async def close(self) -> None:
        self.closed = True


async def test_decision_run_augments_per_epoch_logs_metrics_and_enforces_resume_contract(
    sft_config, tmp_path
):
    rows = [
        _choice_row(state={"i": 0}, options=("a", "b", "c", "d")),
        _noul_row(state={"i": 1}),
        _choice_row(state={"i": 2}, options=("x", "y", "z")),
        _score_row(state={"i": 3}),
    ]
    val_rows = [_noul_row(state="val-noul"), _choice_row(state="val-choice")]
    cfg = _decision_config(
        sft_config,
        tmp_path,
        rows,
        validation=val_rows,
        training={"batch_size": 2, "epochs": 2},
        eval={"every_steps": 2},
        output={"output_dir": str(tmp_path / "runs")},
    )
    renderer = qev_decision_renderer(FakeFastTokenizer(), {})
    trainer = RecordingDecisionTrainer()
    logged: list[tuple[int | None, dict[str, float]]] = []

    class Sink:
        def log(self, values, step=None, step_scoped=None):
            logged.append((step, dict(values)))

    outcome = await Run(cfg, trainer, renderer).execute(Sink())
    assert outcome.ok and outcome.steps == 4
    assert trainer.closed

    # Baseline val at step -1, step 1 (every_steps=2), and final step 3.
    assert len(trainer.val_batches) == 3
    # Every validation call sends canonical unshuffled prompts padded to max width (3).
    val_dumps = [[d.model_dump_json() for d in batch] for batch in trainer.val_batches]
    assert val_dumps[0] == val_dumps[1] == val_dumps[2]
    assert trainer.val_batches[0][0].loss_fn_inputs["target_tokens"].shape == [1, 3]

    # Metrics include decision-specific gauges.
    baseline_step, baseline_gauges = logged[0]
    assert baseline_step == -1
    assert {"val/loss", "val/nll", "val/brier", "val/accuracy", "val/ece"} <= baseline_gauges.keys()
    step0_gauges = logged[1][1]
    assert {"train/loss", "train/nll", "train/brier", "train/accuracy"} <= step0_gauges.keys()

    # Epoch 0 and epoch 1 re-render the same rows with different per-epoch RNG augmentations.
    epoch0_inputs = {
        tuple(d.model_input.to_ints()) for _, batch in trainer.train_batches[:2] for d in batch
    }
    epoch1_inputs = {
        tuple(d.model_input.to_ints()) for _, batch in trainer.train_batches[2:] for d in batch
    }
    assert epoch0_inputs != epoch1_inputs

    # Resume from step 1 (after 2 updates) must replay epoch 1 identically!
    run_dirs = list((tmp_path / "runs").iterdir())
    assert len(run_dirs) == 1
    manifest_path = run_dirs[0] / "checkpoints" / "step-1.json"
    manifest = Manifest.resume_from(str(manifest_path))
    assert manifest is not None
    assert manifest.schedule["loss"] == "slot_readout"
    assert manifest.schedule["brier_weight"] == 1.0

    resumed_trainer = RecordingDecisionTrainer()
    resumed_outcome = await Run(cfg, resumed_trainer, renderer, resume=manifest).execute()
    assert resumed_outcome.ok and resumed_outcome.steps == 2
    assert [[d.model_dump_json() for d in batch] for _, batch in resumed_trainer.train_batches] == [
        [d.model_dump_json() for d in batch] for _, batch in trainer.train_batches[2:]
    ]

    # Changing brier_weight on resume must be refused before provisioning.
    changed_brier = _decision_config(
        sft_config,
        tmp_path,
        rows,
        validation=val_rows,
        training={"batch_size": 2, "epochs": 2, "brier_weight": 0.5},
        output={"output_dir": str(tmp_path / "runs")},
    )
    refused_trainer = RecordingDecisionTrainer()
    refused = await Run(changed_brier, refused_trainer, renderer, resume=manifest).execute()
    assert refused.status == "failed"
    assert refused.reason is not None and "brier_weight" in refused.reason
    assert not refused_trainer.train_batches


async def test_a_decision_run_without_reshuffling_sends_every_epoch_the_same_batches(
    sft_config, tmp_path
):
    """The row order and each row's option order both repeat, so the epochs match exactly."""
    rows = [
        _choice_row(state={"i": 0}, options=("a", "b", "c", "d")),
        _noul_row(state={"i": 1}),
        _choice_row(state={"i": 2}, options=("x", "y", "z")),
        _score_row(state={"i": 3}),
    ]
    cfg = _decision_config(
        sft_config,
        tmp_path,
        rows,
        data={"reshuffle_each_epoch": False},
        training={"batch_size": 2, "epochs": 3},
    )
    trainer = RecordingDecisionTrainer()
    outcome = await Run(cfg, trainer, qev_decision_renderer(FakeFastTokenizer(), {})).execute()
    assert outcome.ok and outcome.steps == 6

    sent = [[d.model_dump_json() for d in batch] for _, batch in trainer.train_batches]
    assert sent[0:2] == sent[2:4] == sent[4:6]


async def test_decision_check_refuses_long_rows_and_previews_readout(
    sft_config, tmp_path, monkeypatch
):
    short_row = _noul_row(state="short")
    too_long_row = _noul_row(state="x" * 1000)
    cfg = _decision_config(
        sft_config,
        tmp_path,
        [short_row, too_long_row],
        model={"max_seq_len": 500},
    )
    monkeypatch.setattr(
        "loops_cookbook.sft.run.build_decision_renderer",
        lambda config: qev_decision_renderer(FakeFastTokenizer(), {}),
    )
    report = await check(cfg)
    text = "\n".join(report.describe())
    assert "slot_readout (brier_weight = 1, row_mean)" in text
    assert "1 row(s) refused" in text
    assert "over max_seq_len 500" in text
    assert "Decision readout of train.jsonl:1: 2 option(s)" in text
    assert "decision_prefix_len" in text
    assert "'A' (yes)=0.9" in text


def test_decision_digest_changes_when_target_or_prefix_changes():
    renderer = qev_decision_renderer(FakeFastTokenizer(), {})
    ex1 = DecisionExample.model_validate(_noul_row(target={"yes": 0.9, "no": 0.1}))
    ex2 = DecisionExample.model_validate(_noul_row(target={"yes": 0.5, "no": 0.5}))
    from loops_cookbook.sft.decision import DecisionSequence

    s1 = DecisionSequence("a.jsonl:1", renderer.render(ex1))
    s2 = DecisionSequence("a.jsonl:1", renderer.render(ex2))
    assert decision_digest([s1], []) != decision_digest([s2], [])


def test_decision_digest_changes_when_a_training_rows_fixed_order_flag_changes():
    renderer = qev_decision_renderer(FakeFastTokenizer(), {})
    row = _noul_row(target={"yes": 0.9, "no": 0.1})
    free = DecisionExample.model_validate(row)
    fixed = DecisionExample.model_validate({**row, "metadata": {"fixed_order": True}})
    from loops_cookbook.sft.decision import DecisionSequence

    s1 = DecisionSequence("a.jsonl:1", renderer.render(free), example=free)
    s2 = DecisionSequence("a.jsonl:1", renderer.render(fixed), example=fixed)
    assert s1.ids == s2.ids
    assert decision_digest([s1], []) != decision_digest([s2], [])


def test_a_prompt_without_a_prefix_boundary_is_refused():
    with pytest.raises(TypeError, match="prefix_len"):
        DecisionPrompt(  # pyright: ignore[reportCallIssue]
            input_ids=(1, 2, 3), slot_ids=(1000,), target=(1.0,), labels=("a",)
        )


def test_render_decision_batch_falls_back_to_canonical_if_augmented_exceeds_max_seq_len():
    class GrowingRenderer:
        def render(self, example, *, rng=None):
            ids = (1, 2, 3, 4) if rng is None else (1, 2, 3, 4, 5, 6)
            return DecisionPrompt(
                input_ids=ids,
                slot_ids=(10, 11),
                target=(1.0, 0.0),
                labels=("yes", "no"),
                prefix_len=2,
            )

        def detokenize(self, ids):
            return ""

    from loops_cookbook.sft.decision import DecisionSequence

    renderer = GrowingRenderer()
    example = DecisionExample.model_validate(_noul_row())
    seq = DecisionSequence("t.jsonl:1", renderer.render(example, rng=None), example=example)
    datums = render_decision_batch([seq], [0], renderer, seed=0, epoch=0, max_seq_len=4)
    assert datums[0].model_input.length == 4


# --- Example importer test ------------------------------------------------------------


def test_sft_decision_example_converter_maps_choice_and_noul_calibrated_rows():
    script = Path(__file__).resolve().parents[3] / "examples" / "sft_decision" / "make_data.py"
    spec = importlib.util.spec_from_file_location("sft_decision_make_data", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    convert_calibrated_row = module.convert

    choice_source = {
        "id": "clinc_oos-001",
        "source": "clinc/clinc_oos",
        "type": "choice",
        "instructions": "Which intent?",
        "state": "bye for now",
        "options": ["goodbye", "greeting"],
        "option_descriptions": ["farewell", "hello"],
        "corrected_soft_label": [0.95, 0.05],
        "soft_label_source": "teacher",
    }
    choice_out = convert_calibrated_row(choice_source)
    parsed_choice = DecisionExample.model_validate(choice_out)
    assert parsed_choice.question.labels == ("goodbye", "greeting")
    assert parsed_choice.target_distribution() == pytest.approx((0.95, 0.05))

    noul_source = {
        "id": "clinc_oos-002",
        "source": "clinc/clinc_oos",
        "type": "noul",
        "instructions": "Is this asking for weather?",
        "state": "what time is it",
        "options": ["false", "true"],
        "option_descriptions": ["", ""],
        "corrected_soft_label": [0.7, 0.3],
        "soft_label_source": "teacher",
    }
    noul_out = convert_calibrated_row(noul_source)
    parsed_noul = DecisionExample.model_validate(noul_out)
    assert parsed_noul.question.labels == ("yes", "no")
    # options=["false", "true"] with [0.7, 0.3] maps yes=0.3, no=0.7!
    assert parsed_noul.target_distribution() == pytest.approx((0.3, 0.7))


def test_sft_decision_judge_example_converters_cover_score_choice_and_noul():
    script = (
        Path(__file__).resolve().parents[3] / "examples" / "sft_decision_judge" / "make_data.py"
    )
    spec = importlib.util.spec_from_file_location("sft_decision_judge_make_data", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    attr_row = {
        "prompt": "Explain photosynthesis briefly.",
        "response": "Plants convert sunlight, water and CO2 into glucose and oxygen.",
        "helpfulness": 4,
        "correctness": 4,
    }
    scored = DecisionExample.model_validate(
        module.score_row(attr_row, "helpfulness", module.HELPFULNESS_CRITERIA, 0)
    )
    assert scored.question.type == "score"
    assert scored.target_distribution() == pytest.approx((0.0, 0.0, 0.0, 0.0, 1.0))

    gated = DecisionExample.model_validate(module.noul_row(attr_row, 1))
    assert gated.question.type == "noul"
    assert gated.target_distribution() == pytest.approx((1.0, 0.0))

    pref_source = {
        "prompt": "Compare A and B.",
        "response_1": "First answer.",
        "response_2": "Second answer.",
        "all_preferences_unprocessed": [
            {"strength": -2},
            {"strength": -1},
            {"strength": 1},
            {"strength": 0},
        ],
    }
    pref_dict = module.preference_row(pref_source, 2)
    assert pref_dict is not None
    assert pref_dict["metadata"]["fixed_order"] is True
    pref = DecisionExample.model_validate(pref_dict)
    assert pref.question.labels == ("response_1", "response_2", "tie")
    assert pref.target_distribution() == pytest.approx((0.5, 0.25, 0.25))
