# SFT: calibrated decision models

This example fine-tunes [baselabs/groundhog-1](https://huggingface.co/baselabs/groundhog-1)
as a decision model with the SFT recipe's `decision` format and the Loops
`slot_readout` loss.

Unlike chat SFT, a decision row does not train on a generated completion. The model
reads a `<state>...</state>` block and a typed question (`choice`, `noul` or `score`),
then predicts a single calibrated probability distribution over up to 256 option tokens
at the final prompt position. Each update minimizes cross-entropy plus a Brier
calibration penalty (`brier_weight = 1.0`) over soft target probabilities, with 2-block
bidirectional attention separating the state prefix from the question block.

For a longer-context multi-type example combining ordinal `score`, `fixed_order`
pairwise `choice`, `noul` and structured JSON states, see
[examples/sft_decision_judge](../sft_decision_judge/).

## Run it

Run these commands from the repository root, with `BASETEN_API_KEY` set in `.env`:

```sh
uv run --with pyarrow python examples/sft_decision/make_data.py   # data/train.jsonl, data/validation.jsonl
uv run loops check examples/sft_decision/sft.toml                 # validate rows and preview readout; launches nothing
uv run loops run   examples/sft_decision/sft.toml                 # one epoch on Loops (billable)
```

`sft.toml` runs on a dedicated deployment (`scope = "dedicated"`) with `max_seq_len = 2048`
for this short-text dataset and tears the run down automatically on exit
(`keep_run = false`); `baselabs/groundhog-1` supports up to `max_seq_len = 131072`
for long-context states. `make_data.py` writes all 16,995 training rows and 1,799
validation rows by default; pass `--train-rows 2000 --validation-rows 200` for a
3-minute smoke run.

## A run

Running `examples/sft_decision/sft.toml` on a dedicated `2×B200` Loops deployment takes
about 19 minutes after provisioning (266 updates across 16,995 training rows, evaluating
1,799 held-out rows every 25 updates). Validation NLL drops from `0.6568` before
training to `0.4730` after one epoch, Brier score drops by 45% (`0.1072` to `0.0590`),
and accuracy rises from `89.2%` to `92.5%`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img alt="Validation NLL on 1,799 held-out rows drops from 0.657 before training to 0.507 at update 25 and 0.473 after 266 updates, with the 10-update mean training NLL falling from 0.530 to about 0.44." src="assets/results.svg">
</picture>

| Update | `val/nll` | `val/brier` | `val/loss` | `val/accuracy` |
|---|---:|---:|---:|---:|
| 0 (base) | 0.6568 | 0.1072 | 0.7640 | 89.2% |
| 25 | 0.5069 | 0.0771 | 0.5840 | 90.6% |
| 50 | 0.4924 | 0.0704 | 0.5628 | 91.4% |
| 75 | 0.4888 | 0.0670 | 0.5558 | 91.7% |
| 100 | 0.4799 | 0.0626 | 0.5426 | 92.0% |
| 150 | 0.4759 | 0.0605 | 0.5364 | 92.0% |
| 200 | 0.4756 | 0.0598 | 0.5355 | 92.7% |
| 250 | 0.4727 | 0.0588 | 0.5314 | 92.6% |
| 266 | 0.4730 | 0.0590 | 0.5320 | 92.5% |

## How it works

`make_data.py` downloads
[m-lagnajit/calibrated-typed-decisions](https://huggingface.co/datasets/m-lagnajit/calibrated-typed-decisions)
(about 11 MB of Parquet). It converts the dataset's `choice` and `noul` rows into
`decision` rows, with `corrected_soft_label` as the target distribution. Rows have 2 to
8 options. The cookbook pads each row's options to the batch's widest option count.

The cookbook selects `QevDecisionRenderer` automatically, because `base_model` is
`baselabs/groundhog-1`. `QevDecisionRenderer` renders the `qev-labels-v2` prompt
format, and it marks where the state ends and the question begins. During training, it
shuffles each `choice` and `noul` question's options together with their target
probabilities, from epoch to epoch. It also writes structured JSON states compactly
half of the time. A row with `metadata.fixed_order = true` keeps its option order and
its state formatting. Validation always scores the canonical prompts. It reports
`val/loss`, `val/nll`, `val/brier`, `val/accuracy` and `val/ece`, the expected
calibration error (ECE).

To train another model family or use another prompt format, set
`[model] renderer = "module:callable"` to a factory that returns a `DecisionRenderer`.
See [docs/reference/sft.md](../../docs/reference/sft.md) for the full contract.
