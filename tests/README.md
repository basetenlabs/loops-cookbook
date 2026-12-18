# Tests

The tests are laid out like this:

```
tests/
  unit/        offline, fast, fakes only            uv run pytest tests/unit
    rl/        scheduler, trainer, datums, config
    llm/       client, Prime adapter, images
    harbor/    runtime, agent base, Blaxel
  contracts/   real tokenizers and image processors  see below
  patterns/    the shipped patterns train, offline, through the shared pipeline
  examples/    the examples built on them
  live/        real providers, opt-in and billable     see below
  equivalence/ training data against a baseline, opt-in see below
  support/     fakes, image builders, the run audit (not tests)
  fixtures/    offline stand-ins for the model and a Harbor environment (not tests)
  test_shipped_configs.py  every shipped training config passes `loops check`, offline
```

`uv run pytest` runs everything. The contract tests skip unless the model files are
available.

## Contract tests

The contract tests render with the real Hugging Face tokenizers and processors of the
supported models. So a renderer bug or a change in `transformers` fails here, with a
diff.

You can give the tests the model files in two ways:

- **Offline.** Point the variable for each model family at a Hugging Face hub cache
  that already holds the pinned snapshots. The variables are
  `LOOPS_QWEN_TOKENIZER_CACHE`, `LOOPS_GLM_TOKENIZER_CACHE`,
  `LOOPS_NEMOTRON_TOKENIZER_CACHE`, `LOOPS_MUSE_TOKENIZER_CACHE`,
  `LOOPS_DEEPSEEK_TOKENIZER_CACHE` and `LOOPS_KIMI_TOKENIZER_CACHE`.
  `contracts/conftest.py` names the pinned snapshots. Also set `HF_HUB_OFFLINE=1`, so
  that processors looked up by name stay local.
- **Download.** Set `LOOPS_DOWNLOAD_CONTRACT_MODELS=1` to fetch the tokenizer and
  processor configs. CI does this, with `uv sync --extra vision` for the image
  processors. The Muse Spark repository is gated, so its tests also need an `HF_TOKEN`
  that has access, and they skip without one.

## Live tests

The live tests run against real Blaxel sandboxes, and the end-to-end tests also use a
real Loops trainer. They cost money, so they skip unless you ask for them:

- `LOOPS_LIVE_BLAXEL=1 uv run --env-file .env pytest tests/live -m live_blaxel` runs
  the Blaxel tests. They need `BL_WORKSPACE` and `BL_API_KEY`.
  - The output tests use one small sandbox and take about three minutes. They check
    that a command's whole output reaches Harbor past Blaxel's 64 KB process record.
    They also check that Blaxel still marks a cut record in the way the cookbook looks
    for.
  - The episode tests run the file transfer, verifier retry and cancellation cleanup
    of the [episode_basics](../examples/episode_basics/) sandbox examples.
  - The image build test builds a new image through the cookbook on every run. It
    checks that a sandbox started from the image runs it and carries the labels from
    `[providers.blaxel] labels`.
- `LOOPS_LIVE_LOOPS=1 uv run --env-file .env pytest tests/live -m live_loops` runs the
  Loops tests. They need `BASETEN_API_KEY` as well as the Blaxel credentials. Each
  end-to-end test deactivates its Loops run, and requires `loops cleanup` to prove that
  every resource was released.
  - The output test trains one step of `live/output_job` on Qwen3.5-4B, which takes
    about twenty minutes.
  - The image test trains one step of `live/vision_job` on GLM-5.3-Flash. In that job,
    a tool returns images over several turns. Loops can't record an image prompt, so
    the job trains without router replay.
  - The trainer normalization contract uses one trainer, with no sampler or sandbox.
    It needs the `custom-loss` extra, and it fails without it. It takes
    zero-learning-rate steps, and compares the gradient norms of the built-in losses,
    for every `loss_aggregation` mode, with those of explicitly reduced custom losses.
    CI never runs it on a PR or a release. The **trainer normalization contract**
    workflow runs it when a maintainer starts it by hand.

## Training equivalence tests

Some changes should leave training untouched, such as a performance change on the
sampling, rendering, evidence or scheduling paths. The equivalence test checks that
claim. It trains a few offline scenarios in a baseline checkout and in yours, and
compares everything the trainer received.

Name the baseline with a git ref, or with the path of another checkout:

```
LOOPS_EQUIVALENCE_BASELINE=origin/main uv run pytest tests/equivalence
```

It takes about twenty seconds. Without the variable, the test skips, so `uv run
pytest` never runs it.

On pull requests that change token packing, CI compares training inputs with the
pull request's base commit. CI also runs the focused admission checks when the
pipeline or capacity broker changes.

The scenarios are in `equivalence/capture.py`. They train with the deterministic
baseline model in `fixtures/offline`, in sync and async schedules, through direct model
access and the Chat Completions gateway. One scenario samples replies of 20,000 to
30,000 tokens whose logprobs include a negative zero and a subnormal. The sampler's
reply depends only on the rollout, the call and the policy version, so the training
data doesn't depend on how tasks interleave. Another scenario uses
`score_centered_cispo` with a nonzero Kullback–Leibler (KL) penalty. It checks that
each training row names the recorded generation and carries KL weights.

The test fails in two cases:

- Your checkout disagrees with itself across two captures. A comparison would then
  prove nothing.
- A step's rewards, advantages or sampled versions differ from the baseline's, or a
  row the trainer received differs. The failure names the scenario, the step and the
  part of the row, such as `loss_fn_inputs.logprobs`.

The scenarios are all RL, and the baseline model's renderer is not a real one. Other
tests cover the rest of the training data:

- SFT data is pinned by golden hashes of every datum the trainer is sent, in
  `unit/sft/test_run.py`. They cover chat, per-turn, image and token datasets.
- Rendering with the real tokenizers and image prompts is covered by the contract
  tests.

### Admission checks

A change to start admission, such as `RunCapacity` or the pipeline's `target` and
`order`, can admit rollouts later than it should without changing any training row. To
check admission, load the admission plugin into the unit and pattern tests:

```
uv run pytest -p tests.equivalence.admission_shadow tests/unit tests/patterns
```

The plugin makes two checks while every test runs:

- The broker skips its queue pass after an event that frees no place. At each skipped
  pass, the plugin runs the full pass without admitting anyone. It fails the test if
  that pass would have admitted a waiting attempt.
- The pipeline caches whether there is room for another group. At each read of the
  cached answer, the plugin computes the answer again from the pipeline's state. It
  fails the test if the two differ.

The terminal summary counts the checks the run made. A run takes about four minutes.

## Fixtures

Each shared fixture lives in the `conftest.py` nearest the tests that use it:

- At the root, `conftest.py` provides `config`, `loops_capabilities` and `loops_check`.
  `loops_capabilities` is what every test, except a live one, is told that Loops serves.
  `loops_check` is an offline `loops check`. The root also provides the Blaxel fakes,
  `blaxel`, `blaxel_services` and `blaxel_sandbox`. It loads the episode rig's `make`
  and `script` from `support/episode_rig.py`.
- Under `unit/`, `conftest.py` provides the in-memory fakes `fake_client`, `fake_prime`
  and `prime_renderer`.
- Under `contracts/`, `conftest.py` provides the model fixtures `glm_tokenizer`,
  `flash_processor`, `flash_renderer`, `qwen_tokenizer` and `cached_vlm_tokenizer`.

The fakes themselves are plain classes in `support/`, in files such as `fakes.py`,
`harness.py`, `fake_blaxel.py` and `offline_run.py`. `ScriptedSampler` and
`ScriptedRenderer` replace the stubs that each test file would otherwise write.
