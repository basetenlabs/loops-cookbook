# Cryptarithmetic from RLVE-Gym

In this example, the model learns to solve cryptarithmetic problems from
[RLVE-Gym](https://github.com/Zhiyuan-Zeng/RLVE). RLVE-Gym is a public collection of
about 400 environments, and each one generates problems from a seed and checks the
answers. The example ports its cryptarithmetic environment, so it needs no extra
packages. On held-out problems, Qwen3.6-35B-A3B goes from solving about 11% to solving
over 80% in 200 updates.

The example builds on the
[custom rollout runtime, in-process, direct](../../patterns/custom_runtime/in_process_direct/)
pattern. Each problem takes one model call, and the episode checks the answer on the
host.

## What this example shows

This example adds three things to the [sat example](../sat/):

- It is the cookbook's comparison of clipped importance sampling policy optimization
  (CISPO) and score-centered REINFORCE, with results from a run of each.
- A reply cut off at the generation limit trains and scores 0. The sat example discards
  a cut-off reply instead.
- It shows how to port one RLVE-Gym environment and check the port against the
  original.

## The problem

Each problem is an addition in base 9, written with nine digits whose values are
hidden. The model has to find a value for each digit that makes the sum hold:

```text
You are given the following equation in this unknown base-9 digit system:
d[5]d[7]d[6]d[2]d[2]d[1]d[3]d[3]d[8]d[6]d[7]d[0]d[7]d[8]d[7]d[4]d[2]d[1]
+
d[5]d[3]d[5]d[8]d[2]d[1]d[3]d[6]d[5]d[3]d[4]d[6]d[8]d[4]d[5]d[6]d[7]d[1]
=
d[2]d[4]d[7]d[0]d[6]d[1]d[6]d[3]d[6]d[0]d[8]d[4]d[3]d[6]d[2]d[3]d[1]d[2]d[8]
```

The answer is the nine values in order, such as `3 2 1 8 6 7 5 0 4`, between
`<answer>` and `</answer>`. The model works out the carries column by column in its
reply, which takes about 11k tokens.

## Run it

Run these commands from the repository root, with `BASETEN_API_KEY` set in `.env`:

```sh
uv run loops check examples/rlve/train.toml
uv run loops run   examples/rlve/train.toml
```

`loops check` launches nothing. `loops run` trains on serverless Loops.
[train_score_centered.toml](train_score_centered.toml) is the same run with
[score-centered REINFORCE](../../docs/reference/training.md#score-centered-reinforce)
instead of CISPO.

## How it works

[rlve_episode.py](rlve_episode.py) is the rollout runtime, and
[cryptarithmetic.py](cryptarithmetic.py) generates and checks the problems.

- **A task is a level and a seed.** The episode generates the problem from them. A
  higher level is a harder problem. Level 6 adds two 18-digit numbers in base 9.
- **The reward is 1 for an answer that makes the sum hold**, and 0 for anything else.
  The episode reads the answer from the reply's last `<answer>` block.
- **A reply cut off at `max_generation_tokens` scores 0 and trains.** Training then
  pushes down replies that run too long.

[make_tasks.py](make_tasks.py) writes a task file. [tasks.jsonl](tasks.jsonl) holds
2,048 training problems, and [eval_tasks.jsonl](eval_tasks.jsonl) holds 64 held-out
ones. `[eval.sets.heldout]` scores the held-out problems twice each, every 20 updates.
To train at another level, run `make_tasks.py` with that level.

The run is async, because replies vary in length. It lets a rollout train however many
updates old it is, and `[rollout] max_concurrent_rollouts` limits the load instead.
Serverless samplers are shared with other users, so keep the requests in flight to a
few hundred at most.

## Picking the level

The example trains at level 6. At that level, the base model solves about 11% of the
held-out problems. That leaves room to learn, and enough groups still contain a success
to give the model a signal.

RLVE-Gym's main idea is adaptive difficulty, which raises the level as the model
improves. This example trains at one fixed level instead. To build a curriculum, run
[make_tasks.py](make_tasks.py) once for each level. It takes a level and a range of
seeds.

## Picking the limit

The generation limit matters more than the level. A run at level 4 with an 8,192-token
limit climbed fast at first, because cut-off replies scored 0 and the model learned to
write shorter ones. Once nothing was cut off, it kept shortening. It stopped searching
for the digits and guessed, and its accuracy collapsed. At 16,384 tokens the replies
settle at about 11k tokens, and the climb is stable.

## The port

[cryptarithmetic.py](cryptarithmetic.py) follows RLVE-Gym at commit `fe3c4d5`, under its
MIT license. For all 2,112 shipped seeds, it writes the same prompts as RLVE-Gym. It
also grades every reply from the runs below the same way RLVE-Gym's verifier does. To
train on another RLVE-Gym environment, port it the same way.

## A run

Both configs ran for 200 updates on serverless Loops. In the top panel, the
solid lines are the share of training rollouts solved, averaged over the last 10
updates. The dots are the share of held-out problems solved at each eval, with a 95%
interval. The bottom panel shows the mean reply length and the mean lag, which
[How off-policy the rollouts were](#how-off-policy-the-rollouts-were) explains.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img alt="Two panels. Top, share of problems solved: held-out eval for CISPO 0.12, 0.21, 0.27, 0.51, 0.59, 0.61, 0.78, 0.79, 0.83, 0.81 and 0.81, and for score-centered REINFORCE 0.11, 0.27, 0.37, 0.46, 0.64, 0.75, 0.77, 0.88, 0.81, 0.90 and 0.91, after 0 to 200 updates in steps of 20, each with a 95% interval reaching 0.04 to 0.09 on either side, drawn over training reward that rises from about 0.12 to about 0.82 for CISPO and to about 0.89 for score-centered REINFORCE. Bottom, mean reply length stays between about 10k and 13k tokens for both, under the 16,384-token limit, and mean lag rises from about 1.5 to a peak of about 4.6 near update 100 for CISPO and about 4.4 near update 55 for score-centered REINFORCE, then falls to about 2." src="assets/results.svg">
</picture>

The table gives the held-out numbers, over 128 rollouts at each eval:

| Update | 0 | 20 | 40 | 60 | 80 | 100 | 120 | 140 | 160 | 180 | 200 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CISPO | 0.12 | 0.21 | 0.27 | 0.51 | 0.59 | 0.61 | 0.78 | 0.79 | 0.83 | 0.81 | 0.81 |
| Score-centered REINFORCE | 0.11 | 0.27 | 0.37 | 0.46 | 0.64 | 0.75 | 0.77 | 0.88 | 0.81 | 0.90 | 0.91 |

Each eval samples the 64 held-out problems twice, and the two samples of one problem
are not independent. So the 95% intervals come from a bootstrap over the 64 problems,
and each reaches 0.04 to 0.09 on either side of its eval's value. At update 200, CISPO's
interval is 0.73 to 0.89, and score-centered REINFORCE's is 0.87 to 0.96.

Score-centered REINFORCE ended ahead. Over the last three evals, at updates 160, 180
and 200, it solved 0.06 more of the held-out problems than CISPO. The 95% interval of
that difference, from a bootstrap over the same problems in both runs, is 0.01 to
0.11. The score-centered run took 6.0 hours and the CISPO run took 4.3, because
replaying expert routes makes each update slower.

Each result comes from one training run per loss. The bootstrap resamples the 64
held-out problems, so it measures the noise of the eval set. It doesn't measure how
much one training run differs from another. So these runs don't settle which loss is
better. The mean lag was also about 3 updates or less, as the next section shows. So
the runs don't test how either loss handles rollouts that are many updates old.

### How off-policy the rollouts were

A rollout's lag is the number of updates between the policy version that sampled it
and the update that trained on it. A lag of 0 means the rollout trained on the policy
that sampled it. Each rollout is one reply, so all of it comes from one policy version.

The configs allow any lag, with `max_steps_off_policy = 200`. Two other settings keep
the lag small. At most 128 requests are in flight, which is two updates' worth of
rollouts. And `admission_steps_ahead = 4` starts groups for at most 4 updates ahead.
This table shows the share of trained rollouts at each lag:

| Lag | 0 | 1 | 2 | 3 | 4 | 5 | Mean |
|---|---|---|---|---|---|---|---|
| CISPO | 0.5% | 2.5% | 25.1% | 37.2% | 27.0% | 7.7% | 3.1 |
| Score-centered REINFORCE | 0.7% | 5.9% | 33.4% | 41.1% | 15.6% | 3.3% | 2.75 |

No rollout trained more than 5 updates after its policy. The chart's bottom panel
shows the mean lag over the run. It peaked at about 4.6 updates near update 100 for
CISPO, and at about 4.4 near update 55 for score-centered REINFORCE. Both runs ended
at a mean lag of about 2.
