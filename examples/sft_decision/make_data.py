"""Write data/train.jsonl and data/validation.jsonl from m-lagnajit/calibrated-typed-decisions.

The dataset combines six public classification benchmarks (CLINC150, Banking77,
Amazon MASSIVE, GoEmotions, Amazon Polarity and SciCite) as typed decision tasks
(``choice`` and ``noul``) with calibrated soft probability targets
(``corrected_soft_label``).

This importer turns its Parquet splits into the ``decision`` contract:

- ``choice`` rows become ``{"type": "choice", "instructions": ..., "criteria": ...}``
  with ``target`` mapped from ``options`` to ``corrected_soft_label``;
- ``noul`` rows (whose ``options`` are ``["false", "true"]``) become
  ``{"type": "noul", "instructions": ..., "criteria": ...}`` with ``target`` mapped to
  ``{"yes": p_true, "no": p_false}``;
- every row is validated against ``DecisionExample`` before it is written.

Run from the repository root; it downloads about 11 MB of Parquet once:

    uv run --with pyarrow python examples/sft_decision/make_data.py
"""

from __future__ import annotations

import argparse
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
BASE_URL = (
    "https://huggingface.co/api/datasets/m-lagnajit/calibrated-typed-decisions/parquet/default"
)
SPLITS = {
    "train": f"{BASE_URL}/train/0.parquet",
    "validation": f"{BASE_URL}/validation/0.parquet",
}
DEFAULT_SIZES = {"train": 0, "validation": 0}


class Skip(Exception):
    """A source row this importer leaves out, and why."""


def download(split: str) -> Path:
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / f"{split}-0.parquet"
    if not path.exists():
        url = SPLITS[split]
        print(f"downloading {url}", file=sys.stderr)
        # Write beside the file and rename, so an interrupted download leaves no file
        # that a later run would take for a finished one.
        partial = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=60) as response:
            partial.write_bytes(response.read())
        partial.replace(path)
    return path


def convert(row: dict[str, Any]) -> dict[str, Any]:
    kind = row.get("type")
    options: list[str] = [str(opt) for opt in (row.get("options") or ())]
    descriptions: list[str] = [str(desc) for desc in (row.get("option_descriptions") or ())]
    probs: list[float] = [float(p) for p in (row.get("corrected_soft_label") or ())]
    if len(options) != len(probs):
        raise Skip("options and corrected_soft_label lengths differ")
    if descriptions and len(descriptions) != len(options):
        raise Skip("options and option_descriptions lengths differ")
    if not descriptions:
        descriptions = [""] * len(options)

    if kind == "choice":
        criteria = {
            option: (description or None)
            for option, description in zip(options, descriptions, strict=True)
        }
        question: dict[str, Any] = {
            "type": "choice",
            "instructions": row.get("instructions") or None,
            "criteria": criteria,
        }
        target = {option: float(prob) for option, prob in zip(options, probs, strict=True)}
    elif kind == "noul":
        by_option = dict(zip(options, probs, strict=True))
        desc_by_option = dict(zip(options, descriptions, strict=True))
        if "true" not in by_option or "false" not in by_option:
            raise Skip(f"noul options missing true/false: {options!r}")
        criteria = {
            key: desc_by_option[key] for key in ("true", "false") if desc_by_option.get(key)
        }
        question = {
            "type": "noul",
            "instructions": row.get("instructions") or None,
            **({"criteria": criteria} if criteria else {}),
        }
        target = {"yes": float(by_option["true"]), "no": float(by_option["false"])}
    else:
        raise Skip(f"unsupported question type {kind!r}")

    example: dict[str, Any] = {
        "state": row["state"],
        "question": question,
        "target": target,
        "metadata": {
            "id": row.get("id"),
            "source": row.get("source"),
            "soft_label_source": row.get("soft_label_source"),
        },
    }
    try:
        DecisionExample.model_validate(example)
    except ValueError as error:
        raise Skip(str(error).splitlines()[0].strip()) from None
    return example


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-rows",
        type=int,
        default=DEFAULT_SIZES["train"],
        help="Training rows to write (0 writes every row in the split).",
    )
    parser.add_argument(
        "--validation-rows",
        type=int,
        default=DEFAULT_SIZES["validation"],
        help="Validation rows to write (0 writes every row in the split).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Shuffle seed before subsampling.")
    args = parser.parse_args()

    from pyarrow import parquet

    DATA.mkdir(parents=True, exist_ok=True)
    limits = {"train": args.train_rows, "validation": args.validation_rows}
    skipped: Counter[str] = Counter()

    for split, limit in limits.items():
        rows = parquet.read_table(download(split)).to_pylist()
        rng = random.Random(args.seed)
        rng.shuffle(rows)
        examples: list[dict[str, Any]] = []
        for row in rows:
            if limit and len(examples) >= limit:
                break
            try:
                examples.append(convert(row))
            except Skip as reason:
                skipped[str(reason)] += 1
        out_path = DATA / f"{split}.jsonl"
        with out_path.open("w", encoding="utf-8") as handle:
            handle.writelines(
                json.dumps(example, ensure_ascii=False) + "\n" for example in examples
            )
        types = Counter(example["question"]["type"] for example in examples)
        sources = Counter(example["metadata"]["source"] for example in examples)
        print(f"{split}: {len(examples)} rows -> {out_path.relative_to(HERE)}")
        print(f"  types: {dict(types)}")
        print(f"  sources: {dict(sources)}")

    if skipped:
        print("left out:")
        for reason, count in skipped.most_common():
            print(f"  {count:6d}  {reason}")


if __name__ == "__main__":
    main()
