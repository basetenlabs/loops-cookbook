"""Fine-tune groundhog-1 on decision rows with the `slot_readout` loss, then compare.

The script scores the validation rows with the base model, trains a LoRA adapter for
one epoch, scores the validation rows again and saves the adapter's sampler weights.
It deactivates the Loops run when it finishes.

Run from the repository root, with `BASETEN_API_KEY` set in `.env`:

    uv run python examples/sft_decision/train.py
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from baseten.loops import AdamParams, Datum, ServiceClient, TrainingClient
from decision_prompt import DecisionTokenizer, make_datum, option_probs
from dotenv import load_dotenv
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
MODEL = "baselabs/groundhog-1"
LOSS = "slot_readout"
# The Brier term pulls the option probabilities toward the target, which keeps the
# model calibrated. groundhog-1 was trained with weight 1.0. The trainer averages
# slot_readout over rows, not tokens, and it refuses a request that doesn't say so.
LOSS_CONFIG = {"brier_weight": 1.0, "skip_token_normalization": False}
# Bounds each trainer call, including a long first one while the trainer warms up.
TIMEOUT = 1800.0


def load_rows(path: Path) -> list[dict[str, Any]]:
    """Read one decision row per JSONL line."""
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def prepare(
    rows: list[dict[str, Any]],
    dtok: DecisionTokenizer,
    max_seq_len: int,
    rng: random.Random | None = None,
) -> list[Datum]:
    """Render each row and build its datum, dropping rows longer than `max_seq_len`.

    With `rng`, each row lists its options in a random order, and a structured state is
    written as compact JSON half the time. groundhog-1's training did both.

    A row that is too long can't be truncated, because truncation removes the readout
    token. The script drops it instead.
    """
    datums = []
    for index, row in enumerate(rows):
        try:
            order, compact = None, False
            if rng is not None:
                n = len(dtok.render(row["state"], row["question"]).labels)
                order, compact = rng.sample(range(n), n), rng.random() < 0.5
            prompt = dtok.render(row["state"], row["question"], order, compact)
            if len(prompt.input_ids) <= max_seq_len:
                datums.append(make_datum(prompt, row["target"], len(prompt.slot_ids)))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Row {index}: {error}") from error
    if not datums:
        raise ValueError(f"No row fits in {max_seq_len} tokens.")
    return datums


def by_width(datums: Sequence[Datum]) -> list[list[Datum]]:
    """Group datums into one request per slot width.

    One `forward_backward` request needs a single width. The trainer averages the loss
    over all the rows of an update, however many requests carry them.
    """
    groups: dict[int, list[Datum]] = {}
    for datum in datums:
        groups.setdefault(datum.loss_fn_inputs["target_tokens"].shape[1], []).append(datum)
    return list(groups.values())


def evaluate(client: TrainingClient, datums: list[Datum]) -> str:
    """Return accuracy and mean negative log-likelihood (NLL) of the target option."""
    correct, nll = 0, 0.0
    for group in by_width(datums):
        out = client.forward(group, loss_fn=LOSS, loss_fn_config=LOSS_CONFIG).result(
            timeout=TIMEOUT
        )
        for datum, output in zip(group, out.loss_fn_outputs, strict=True):
            probs = option_probs(output["logprobs"], datum)
            target = datum.loss_fn_inputs["weights"].data[: len(probs)]
            best = max(range(len(target)), key=target.__getitem__)
            correct += max(range(len(probs)), key=probs.__getitem__) == best
            nll -= math.log(max(probs[best], 1e-12))
    return f"accuracy {correct / len(datums):.3f}, NLL {nll / len(datums):.3f}"


def learning_rate(step: int, total: int, peak: float) -> float:
    """Warm up linearly from 0 over the first 3% of updates, then decay to 0 on a cosine.

    The first update runs at learning rate 0, as in groundhog-1's training.
    """
    warmup = max(1, round(0.03 * total))
    if step < warmup:
        return peak * step / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * progress))


def main() -> None:
    """Score, train, score again and save."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=Path, default=HERE / "data" / "train.jsonl")
    parser.add_argument("--validation", type=Path, default=HERE / "data" / "validation.jsonl")
    parser.add_argument("--rows-per-update", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--max-seq-len", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    load_dotenv()

    # Build every datum before the trainer starts, so a bad row fails before billing.
    dtok = DecisionTokenizer(AutoTokenizer.from_pretrained(MODEL))
    rng = random.Random(args.seed)
    train = load_rows(args.train)
    rng.shuffle(train)
    train_datums = prepare(train, dtok, args.max_seq_len, rng)
    validation = prepare(load_rows(args.validation), dtok, args.max_seq_len)
    print(f"{len(train_datums)} training and {len(validation)} validation rows")
    updates = [
        train_datums[i : i + args.rows_per_update]
        for i in range(0, len(train_datums), args.rows_per_update)
    ]
    if len(updates) < 2:
        raise ValueError("Training needs at least 2 updates, because the first runs at rate 0.")

    client = ServiceClient().create_lora_training_client(
        base_model=MODEL, rank=args.rank, max_seq_len=args.max_seq_len
    )
    print(f"run {client.run_id}")
    try:
        print(f"before training: {evaluate(client, validation)}")
        for step, batch in enumerate(updates):
            loss = 0.0
            for group in by_width(batch):
                result = client.forward_backward(
                    group, loss_fn=LOSS, loss_fn_config=LOSS_CONFIG
                ).result(timeout=TIMEOUT)
                loss += result.loss * len(group)
            lr = learning_rate(step, len(updates), args.learning_rate)
            # groundhog-1 trained with Adam's epsilon at 1e-8. The other settings are
            # the SDK's defaults.
            client.optim_step(AdamParams(learning_rate=lr, eps=1e-8)).result(timeout=TIMEOUT)
            print(f"update {step + 1}/{len(updates)}: loss {loss / len(batch):.4f}")
        print(f"after training: {evaluate(client, validation)}")
        saved = client.save_weights_for_sampler(name=f"step-{len(updates)}").result(timeout=TIMEOUT)
        print(f"saved the adapter as {saved.path}")
    finally:
        client.deactivate()
        print(f"deactivated run {client.run_id}")


if __name__ == "__main__":
    main()
