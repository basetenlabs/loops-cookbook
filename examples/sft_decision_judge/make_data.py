"""Write data/train.jsonl and data/validation.jsonl from nvidia/HelpSteer2.

This importer builds a multi-type decision dataset exercising all three question types
and structured JSON states:

- ``score``: ordinal 0 to 4 ratings for ``helpfulness`` and ``correctness`` (never
  shuffled during training);
- ``choice`` with ``metadata.fixed_order = true``: pairwise ``response_1`` /
  ``response_2`` / ``tie`` preference judgments whose soft targets are empirical vote
  proportions across human raters;
- ``noul``: binary ship-gate questions asking whether both helpfulness and correctness
  are at least 3 out of 4 (shuffled per epoch during training).

Every row is validated against ``DecisionExample`` before it is written.

Run from the repository root (uses only the Python standard library):

    uv run python examples/sft_decision_judge/make_data.py
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from loops_cookbook.sft import DecisionExample

HERE = Path(__file__).resolve().parent
DATA, RAW = HERE / "data", HERE / "data" / "raw"
BASE_URL = "https://huggingface.co/datasets/nvidia/HelpSteer2/resolve/main"

HELPFULNESS_CRITERIA = [
    "Not helpful at all: off-topic, refuses without reason, or fails to address the prompt.",
    "Minimally helpful: misses key parts of the request or gives mostly unhelpful content.",
    "Moderately helpful: partially addresses the prompt with noticeable gaps or issues.",
    "Helpful: clearly addresses the prompt with only minor room for improvement.",
    "Very helpful: thorough, directly answers the prompt, and well tailored to the user.",
]

CORRECTNESS_CRITERIA = [
    "Mostly incorrect: contains major factual errors, fabricated claims, or broken reasoning.",
    "Largely incorrect: several significant inaccuracies undermine the answer.",
    "Partially correct: mixes accurate information with meaningful errors or omissions.",
    "Mostly correct: accurate overall with at most minor imprecisions.",
    "Completely correct: factually accurate and sound throughout.",
]


def download(rel_path: str) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / rel_path.replace("/", "_")
    if not path.exists():
        url = f"{BASE_URL}/{rel_path}"
        print(f"downloading {url}", file=sys.stderr)
        req = urllib.request.Request(url, headers={"User-Agent": "loops-cookbook"})
        # Write beside the file and rename, so an interrupted download leaves no file
        # that a later run would take for a finished one.
        partial = path.with_suffix(".part")
        with urllib.request.urlopen(req, timeout=60) as resp:
            partial.write_bytes(resp.read())
        partial.replace(path)
    return path


def load_jsonl_gz(rel_path: str) -> list[dict[str, Any]]:
    raw = gzip.decompress(download(rel_path).read_bytes()).decode("utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def score_row(row: dict[str, Any], metric: str, criteria: list[str], idx: int) -> dict[str, Any]:
    value = int(row[metric])
    return {
        "state": {"prompt": row["prompt"], "response": row["response"]},
        "question": {
            "type": "score",
            "instructions": f"Rate the assistant response's {metric} on a 0 to 4 scale.",
            "criteria": criteria,
        },
        "target": {str(value): 1.0},
        "metadata": {"source": f"helpsteer2_{metric}", "id": f"{metric}_{idx}"},
    }


def noul_row(row: dict[str, Any], idx: int) -> dict[str, Any]:
    good = int(row["helpfulness"]) >= 3 and int(row["correctness"]) >= 3
    return {
        "state": {"prompt": row["prompt"], "response": row["response"]},
        "question": {
            "type": "noul",
            "instructions": (
                "Is the assistant response both helpful and factually correct enough to ship?"
            ),
            "criteria": {
                "true": "Both helpfulness and correctness are at least 3 out of 4.",
                "false": "Either helpfulness or correctness is below 3 out of 4.",
            },
        },
        "target": {"yes": 1.0} if good else {"no": 1.0},
        "metadata": {"source": "helpsteer2_ship_gate", "id": f"noul_{idx}"},
    }


def preference_row(row: dict[str, Any], idx: int) -> dict[str, Any] | None:
    votes = row.get("all_preferences_unprocessed") or []
    counts = {"response_1": 0.0, "response_2": 0.0, "tie": 0.0}
    for vote in votes:
        strength = vote.get("strength")
        if strength is None:
            continue
        if strength < 0:
            counts["response_1"] += 1.0
        elif strength > 0:
            counts["response_2"] += 1.0
        else:
            counts["tie"] += 1.0
    total = sum(counts.values())
    if total <= 0:
        return None
    target = {key: count / total for key, count in counts.items()}
    return {
        "state": {
            "prompt": row["prompt"],
            "response_1": row["response_1"],
            "response_2": row["response_2"],
        },
        "question": {
            "type": "choice",
            "instructions": "Which assistant response is better for the user's prompt?",
            "criteria": {
                "response_1": "Response 1 is better overall.",
                "response_2": "Response 2 is better overall.",
                "tie": "Both responses are roughly equal in quality.",
            },
        },
        "target": target,
        "metadata": {
            "source": "helpsteer2_preference",
            "id": f"pref_{idx}",
            "fixed_order": True,
            "n_raters": int(total),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="Shuffle seed for sampling rows.")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    DATA.mkdir(parents=True, exist_ok=True)

    train_attr = load_jsonl_gz("train.jsonl.gz")
    val_attr = load_jsonl_gz("validation.jsonl.gz")
    prefs = load_jsonl_gz("preference/preference.jsonl.gz")

    rng.shuffle(train_attr)
    rng.shuffle(val_attr)
    train_pref = [row for row in prefs if row.get("split") == "train"]
    val_pref = [row for row in prefs if row.get("split") != "train"]
    rng.shuffle(train_pref)
    rng.shuffle(val_pref)

    train_rows: list[dict[str, Any]] = [
        *(
            score_row(r, "helpfulness", HELPFULNESS_CRITERIA, i)
            for i, r in enumerate(train_attr[:3000])
        ),
        *(
            score_row(r, "correctness", CORRECTNESS_CRITERIA, i)
            for i, r in enumerate(train_attr[3000:6000])
        ),
        *(noul_row(r, i) for i, r in enumerate(train_attr[6000:10000])),
    ]
    kept = 0
    for i, row in enumerate(train_pref):
        example = preference_row(row, i)
        if example is not None:
            train_rows.append(example)
            kept += 1
            if kept == 6000:
                break

    val_rows: list[dict[str, Any]] = [
        *(
            score_row(r, "helpfulness", HELPFULNESS_CRITERIA, i)
            for i, r in enumerate(val_attr[:250])
        ),
        *(
            score_row(r, "correctness", CORRECTNESS_CRITERIA, i)
            for i, r in enumerate(val_attr[250:500])
        ),
        *(noul_row(r, i) for i, r in enumerate(val_attr[500:1000])),
    ]
    for i, row in enumerate(val_pref):
        example = preference_row(row, i)
        if example is not None:
            val_rows.append(example)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    for split, rows in (("train", train_rows), ("validation", val_rows)):
        for row in rows:
            DecisionExample.model_validate(row)
        out_path = DATA / f"{split}.jsonl"
        with out_path.open("w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        types = Counter(row["question"]["type"] for row in rows)
        fixed = sum(1 for row in rows if row["metadata"].get("fixed_order") is True)
        print(f"{split}: {len(rows)} rows -> {out_path.relative_to(HERE)}")
        print(f"  types: {dict(types)} | fixed_order: {fixed}")


if __name__ == "__main__":
    main()
