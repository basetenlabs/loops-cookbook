"""Score the base model and a trained adapter on held-out decisions, read from a sampler.

Training reports validation numbers from the trainer. This script asks whether a
served model gives the same decisions. It renders each validation row's canonical
prompt, sends it to a standalone Loops sampler, and reads the logprob of every option
label at the final prompt position. It skips the rows that training validation drops,
which are rows the renderer refuses and rows longer than `max_seq_len`. It then scores
those readouts the way training scores validation, with `val/loss`, `val/nll`,
`val/brier`, `val/accuracy` and `val/ece`.

Run it with the adapter a run saved. The run's log names the run and its last update:

    uv run python examples/sft_decision/evaluate.py \\
        --adapter bt://loops:<run id>/sampler_weights/step-<N>

Each request asks for the option labels' logprobs (`logprob_token_ids`) and passes the
prompt's state/question boundary (`vllm_xargs["decision_prefix_len"]`), so the sampler
can attend over the prompt the way the trainer does. A reply echoes the boundary when
it reached the sampler, and `boundary_echoed` counts those replies. The sampler reports
processed logprobs, so every request samples at temperature 1 with no truncation.

Both samplers bill while they are up, and the script deactivates them on the way out.
Results go to evaluation.json beside this file, with one record per row and model. The
script writes the file after each model, so the base model's scores survive a failure
on the adapter.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
from baseten.loops import ServiceClient
from baseten.loops.models import ModelInput, SamplingParams

from loops_cookbook.cli import (
    config_directory,
    configure_logging,
    load_environment,
    make_config_dir_importable,
)
from loops_cookbook.sft import (
    DecisionPrompt,
    Refused,
    build_decision_renderer,
    load_rows,
    score_readouts,
    supervise_decision,
)
from loops_cookbook.sft.cli import load_config

HERE = Path(__file__).resolve().parent


async def read_out(sampler, prompt: DecisionPrompt) -> tuple[np.ndarray, bool]:
    """Return the option logprobs at the final prompt position, and whether the boundary was echoed."""
    params = SamplingParams(
        max_tokens=1,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        min_p=0.0,
        logprob_token_ids=list(prompt.slot_ids),
        vllm_xargs={"decision_prefix_len": prompt.prefix_len},
    )
    response = await sampler.sample_async(ModelInput.from_ints(list(prompt.input_ids)), 1, params)
    (sequence,) = response.sequences
    # The SDK refuses a reply that lacks any requested id, so every option is present.
    row = sequence.top_logprobs[0]
    return np.array([row[token] for token in prompt.slot_ids]), (
        response.decision_prefix_len is not None
    )


async def evaluate(label: str, sampler, cases, *, brier_weight: float, concurrency: int):
    limit = asyncio.Semaphore(concurrency)

    async def one(case):
        async with limit:
            return await read_out(sampler, case[1])

    # A failed row cancels the rest and waits for them, so no request outlives the sampler.
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(one(case)) for case in cases]
    results = [task.result() for task in tasks]
    readouts = [
        (logprobs, np.array(prompt.target))
        for (_, prompt), (logprobs, _) in zip(cases, results, strict=True)
    ]
    scored = score_readouts(readouts, brier_weight=brier_weight, with_ece=True)
    echoed = sum(confirmed for _, confirmed in results)
    records = []
    for (name, prompt), (logprobs, _) in zip(cases, results, strict=True):
        probs = np.exp(logprobs - np.logaddexp.reduce(logprobs))
        records.append(
            {
                "model": label,
                "row": name,
                "labels": list(prompt.labels),
                "target": list(prompt.target),
                "probabilities": [round(float(p), 6) for p in probs],
            }
        )
    summary = {
        "loss": scored.loss,
        "nll": scored.nll,
        "brier": scored.brier,
        "accuracy": scored.accuracy,
        "ece": scored.ece,
        "boundary_echoed": f"{echoed}/{len(cases)}",
    }
    return summary, records


async def deactivate(label: str, sampler) -> None:
    """Shut a standalone sampler down, and say so loudly when that fails."""
    try:
        await sampler.deactivate_async()
    # Any failure leaves a sampler billing, so every failure gets the same warning.
    except Exception as error:  # noqa: BLE001
        print(f"The {label} sampler was NOT deactivated ({error}). It bills until you stop it.")


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score the base model and an adapter on held-out decisions."
    )
    parser.add_argument("--config", type=Path, default=HERE / "sft.toml")
    parser.add_argument("--adapter", required=True, help="bt://loops:<run>/sampler_weights/<name>")
    parser.add_argument("--limit", type=int, default=0, help="Rows to score. 0 scores them all.")
    parser.add_argument("--concurrency", type=int, default=32)
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    # The SDK logs each sampler's ID as it provisions it.
    configure_logging(verbose=False, style="plain")
    directory = config_directory(args.config)
    load_environment(directory)
    # A custom renderer named by the config lives beside it, as in training.
    make_config_dir_importable(directory)
    config = load_config(args.config)
    assert config.data.validation, "evaluate needs [data] validation"
    assert config.training.brier_weight is not None, "evaluate needs a slot_readout config"
    renderer = build_decision_renderer(config)
    rows = load_rows(config.data.validation, "decision")
    if args.limit:
        rows = rows[: args.limit]
    budget, scope = config.model.max_seq_len, config.compute.scope
    # Training validation drops the rows it can't render or fit, so skip the same rows.
    cases = []
    for row in rows:
        try:
            sequence = supervise_decision(row, renderer, max_seq_len=budget, keep_example=False)
        except Refused as refusal:
            print(f"Skipping {row.name}: {refusal}")
            continue
        cases.append((row.name, sequence.prompt()))
    if not cases:
        raise SystemExit("No validation rows to score, so no sampler was started.")

    service = ServiceClient(availability_model="spot" if config.compute.spot_job else "standard")
    # Fail on a wrong adapter path before the base sampler starts billing.
    await service.get_checkpoint_async(args.adapter)
    summaries, records, samplers = {}, [], {}
    summary = {"adapter": args.adapter, "rows": len(cases), "scores": summaries}
    try:
        for label, base_model, model_path in (
            ("base", config.model.base_model, None),
            ("trained", None, args.adapter),
        ):
            # The SDK deactivates a sampler whose startup fails or is cancelled.
            samplers[label] = await service.create_sampling_client_async(
                base_model=base_model, model_path=model_path, max_seq_len=budget, scope=scope
            )
            summaries[label], scored = await evaluate(
                label,
                samplers[label],
                cases,
                brier_weight=config.training.brier_weight,
                concurrency=args.concurrency,
            )
            records.extend(scored)
            # Written after each model, so a failure on the adapter keeps the base scores.
            (HERE / "evaluation.json").write_text(
                json.dumps({**summary, "records": records}, indent=2)
            )
            await deactivate(label, samplers[label])
            del samplers[label]
    finally:
        for label, sampler in samplers.items():
            await deactivate(label, sampler)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
