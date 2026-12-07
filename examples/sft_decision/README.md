# Supervised fine-tuning: a decision model

This example fine-tunes [baselabs/groundhog-1](https://huggingface.co/baselabs/groundhog-1),
a decision model, on BANKING77 intent classification. A decision model reads a
**state** and a **question**, and it returns a probability for each of the question's
options. It never generates text.

The example trains a low-rank adaptation (LoRA) adapter with the `slot_readout` loss.
Before and after training, it scores 200 held-out rows, so you can see what the
adapter changed.

This example doesn't use `loops run`. The cookbook's supervised fine-tuning (SFT)
recipe trains on
conversations, and a decision model trains on option probabilities instead. So
`train.py` calls the `baseten-loops` SDK directly.

> **Preview.** `slot_readout` needs the `baseten-loops` 0.38.1.dev1 preview build or
> later, which this branch's lockfile installs. Your workspace must also be enabled
> for groundhog-1 training. Sampling from the trained adapter is not available yet.

## Run it

Run these commands from the repository root, with `BASETEN_API_KEY` set in `.env`:

```sh
uv run --with datasets python examples/sft_decision/make_data.py   # data/train.jsonl, data/validation.jsonl
uv run python examples/sft_decision/train.py                         # one epoch on Loops (billable)
```

`train.py` prints the validation scores before and after training, the loss of each
update, and the path of the saved adapter. It deactivates its Loops run when it
finishes.

## Your own data

Each row in a JSONL file holds one state, one question and a target:

```json
{"state": "I was charged twice.", "question": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "Charges, refunds", "technical": null}}, "target": {"billing": 1.0}}
```

The state is text or JSON. A question has one of three types:

- A `choice` question maps each option's label to a description, or to `null`. It can
  have up to 255 options.
- A `noul` question is yes or no. Its target labels are `yes` and `no`.
- A `score` question lists one description per level, up to 10 levels. Its target
  labels are `"0"`, `"1"` and so on.

The target maps labels to probabilities. A target can spread probability over several
options, and the script normalizes it to sum to 1. Every key must be one of the
question's labels, and every value must be a non-negative number. `train.py` checks
every row before it starts the trainer, and it names the first row that fails. Pass
your files with `--train` and `--validation`.

## How it works

`decision_prompt.py` renders each row in the prompt format that groundhog-1 was
trained on. The format writes the state, then the question, then the options, each
behind a slot label such as `A`, `B` or `AA`. The prompt ends at the readout token,
`<channel|>`. The model's logit for each slot label at that token is the option's
score.

`make_datum` turns a rendered row into one
[`Datum`](https://docs.baseten.co/reference/sdk/loops/types) with three
`loss_fn_inputs`:

| Key | Shape | Content |
| --- | --- | --- |
| `decision_prefix_len` | `[]`, int64 | The number of tokens up to the end of the state block. |
| `target_tokens` | `[1, W]`, int64 | The token ID of each option's slot label, padded with `-100` up to width `W`. |
| `weights` | `[1, W]`, float32 | The target probability of each option, 0 on padding. |

The model's full-attention layers read the state and the question as two blocks.
`decision_prefix_len` tells the trainer where the first block ends.

Each `forward` and `forward_backward` call passes `loss_fn="slot_readout"` and a
`loss_fn_config` with `"skip_token_normalization": False`. The trainer averages this
loss over rows, not tokens, and it refuses a call without that setting.

The trainer reads at most 256 slots. Every datum in one `forward_backward` call must
have the same width `W`. `train.py` groups each update's rows by option count and
sends one call for each group. The trainer averages the loss over all the rows of an
update, so the grouping doesn't change the update.

`train.py` lists each training row's options in a random order. It also writes a
structured state as compact JSON for half the training rows. groundhog-1's own
training did both. The script drops rows longer than `--max-seq-len` instead of
truncating them, because truncation would remove the readout token.

## Settings

The loss adds a Brier term to the cross-entropy over the options. The Brier term is
the squared error between the option probabilities and the target, and it keeps the
probabilities calibrated. The script gives it weight 1.0, as groundhog-1's training
did.

The script uses Adam with an epsilon of 1e-8 and gradient clipping at 1.0. Its
learning rate starts at 0, warms up over the first 3% of updates and then decays to 0
on a cosine.

groundhog-1 itself was a full fine-tune at learning rate 5e-6. Loops trains a LoRA
adapter, so the script defaults to rank 32 and learning rate 1e-4. `--max-seq-len` can
be 32768, 65536 or 131072.
