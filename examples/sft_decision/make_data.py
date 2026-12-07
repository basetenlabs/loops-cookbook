"""Write data/train.jsonl and data/validation.jsonl from BANKING77.

BANKING77 (mteb/banking77, CC BY 4.0) labels customer messages with one of 77 banking
intents. Each row becomes one decision row. The customer message is the state, and
the question is a choice among the 77 intents. The target puts probability 1 on the
labelled intent.

Run from the repository root:

    uv run --with datasets python examples/sft_decision/make_data.py
"""

from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset

DATA = Path(__file__).resolve().parent / "data"
TRAIN_ROWS = 2000
VALIDATION_ROWS = 200


def main() -> None:
    """Write the training and validation rows."""
    dataset = load_dataset("mteb/banking77")
    intents = sorted(set(dataset["train"]["label_text"]))
    question = {
        "type": "choice",
        "instructions": "Which intent does the customer message express?",
        # Each intent name is its own label. The descriptions stay empty.
        "criteria": dict.fromkeys(intents),
    }
    DATA.mkdir(exist_ok=True)
    for split, out, count in (
        ("train", "train.jsonl", TRAIN_ROWS),
        ("test", "validation.jsonl", VALIDATION_ROWS),
    ):
        rows = dataset[split].shuffle(seed=0).select(range(count))
        with open(DATA / out, "w") as f:
            for example in rows:
                row = {
                    "state": example["text"],
                    "question": question,
                    "target": {example["label_text"]: 1.0},
                }
                f.write(json.dumps(row) + "\n")
        print(f"wrote {count} rows to {DATA / out}")


if __name__ == "__main__":
    main()
