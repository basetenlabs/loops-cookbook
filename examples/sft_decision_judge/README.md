# SFT: multi-type decision judge (HelpSteer2)

This example fine-tunes [baselabs/groundhog-1](https://huggingface.co/baselabs/groundhog-1)
as a calibrated judge of large language model (LLM) responses, on
[nvidia/HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2). It uses all
three decision question types, `score`, `choice` and `noul`, with structured JSON
states. Its prompts are longer, so it sets `max_seq_len = 32768`.

For a shorter, faster introduction focused on `choice` and `noul` soft labels, see
[examples/sft_decision](../sft_decision/).

## Run it

Run these commands from the repository root, with `BASETEN_API_KEY` set in `.env`:

```sh
uv run python examples/sft_decision_judge/make_data.py   # data/train.jsonl, data/validation.jsonl
uv run loops check examples/sft_decision_judge/sft.toml  # validate rows and preview readout; launches nothing
uv run loops run   examples/sft_decision_judge/sft.toml  # one epoch on Loops (billable)
```

`sft.toml` runs on a dedicated deployment (`scope = "dedicated"`) with
`max_seq_len = 32768` and tears the run down automatically on exit (`keep_run = false`).

## A run

Running `examples/sft_decision_judge/sft.toml` on a dedicated `2×B200` Loops deployment
takes about 55 minutes after provisioning (250 updates across 16,000 training rows,
evaluating 1,448 held-out rows every 25 updates). Validation NLL drops from `0.8309` to
`0.6986`, Brier score drops from `0.4228` to `0.3603`, calibration error (`val/ece`)
drops from `0.0402` to `0.0273`, and aggregate accuracy rises from `63.1%` to `68.9%`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img alt="Validation NLL on 1,448 held-out HelpSteer2 rows drops from 0.831 before training to 0.730 at update 25 and 0.699 after 250 updates, with the 10-update mean training NLL falling from 0.845 to about 0.69." src="assets/results.svg">
</picture>

| Update | `val/nll` | `val/brier` | `val/loss` | `val/accuracy` | `val/ece` |
|---|---:|---:|---:|---:|---:|
| 0 (base) | 0.8309 | 0.4228 | 1.2537 | 63.1% | 0.0402 |
| 25 | 0.7304 | 0.3759 | 1.1063 | 68.0% | 0.0486 |
| 50 | 0.7248 | 0.3733 | 1.0981 | 68.0% | 0.0361 |
| 75 | 0.7103 | 0.3653 | 1.0756 | 68.2% | 0.0223 |
| 100 | 0.7149 | 0.3686 | 1.0835 | 68.4% | 0.0188 |
| 150 | 0.7069 | 0.3640 | 1.0709 | 68.8% | 0.0253 |
| 200 | 0.7004 | 0.3614 | 1.0618 | 68.6% | 0.0189 |
| 250 | 0.6986 | 0.3603 | 1.0589 | 68.9% | 0.0273 |

Evaluating the trained adapter separately on each question type shows gains on all three
tasks without degrading any slice:

| Validation slice | Rows | `val/nll` | `val/brier` | `val/loss` | `val/accuracy` |
|---|---:|---|---|---|---|
| `score` (ordinal 0–4) | 500 | `1.2688 -> 1.0877` | `0.6580 -> 0.5851` | `1.9268 -> 1.6728` | `42.0% -> 52.8%` |
| `choice` (`fixed_order = true`, multi-rater soft labels) | 448 | `0.6639 -> 0.5322` | `0.2259 -> 0.1809` | `0.8898 -> 0.7131` | `74.3% -> 75.4%` |
| `noul` (binary ship-gate) | 500 | `0.5427 -> 0.4585` | `0.3639 -> 0.2962` | `0.9066 -> 0.7547` | `74.2% -> 79.2%` |
| All slices combined | 1,448 | `0.8309 -> 0.6986` | `0.4228 -> 0.3603` | `1.2537 -> 1.0589` | `63.1% -> 68.9%` |

## How it works

`make_data.py` downloads `nvidia/HelpSteer2`'s attribute and preference splits and
builds 16,000 training rows and 1,448 validation rows across three question types:

- **`score` questions** rate `helpfulness` and `correctness` from 0 to 4. There are
  6,000 training rows and 500 validation rows. `QevDecisionRenderer` keeps the levels
  in order during training, and varies only the JSON state's formatting.
- **`choice` questions** compare `response_1`, `response_2` and `tie`. There are 6,000
  training rows and 448 validation rows. Their soft targets are the shares of human
  rater votes in `all_preferences_unprocessed`. Each row sets
  `metadata.fixed_order = true`, so its options and its JSON state keep their canonical
  layout during training.
- **`noul` questions** ask whether a response is ready to ship, which means
  `helpfulness >= 3` and `correctness >= 3`. There are 4,000 training rows and 500
  validation rows. Their options are shuffled each epoch, and their JSON states are
  written compactly half of the time.

Every batch mixes 2-, 3- and 5-option rows and pads `target_tokens` (`-100`) and
`weights` (`0.0`) automatically to the batch's widest option count. See
[docs/reference/sft.md](../../docs/reference/sft.md) for the full `decision` contract.
