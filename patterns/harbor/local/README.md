# Train a local Harbor agent with Chat Completions

Use this pattern when your Harbor agent runs as a separate program, such as a
command-line tool or a binary. The program runs on the training machine and sends
OpenAI Chat Completions requests to the cookbook's gateway. The gateway calls the
current Loops sampler and records the exact token IDs and log probabilities for
reinforcement learning (RL). See the [model access reference](../../../docs/reference/model-access.md#over-http).

Harbor starts one trial for each attempt at a task. `LocalAgent` starts the program
for that trial. The program uses the Blaxel API to act inside the trial's sandbox.
Harbor manages the sandbox lifecycle.

## Run the example on Blaxel

Use a Baseten workspace with Loops enabled and a Blaxel workspace. Set
`BASETEN_API_KEY`, `BL_WORKSPACE`, and `BL_API_KEY` in `.env` at the repository root.

Run these commands from the repository root.

```sh
uv sync --extra harbor-blaxel
uv run loops check patterns/harbor/local/train_blaxel.toml
uv run loops run patterns/harbor/local/train_blaxel.toml
```

`loops check` validates the config without starting resources. `loops run` starts
a dedicated trainer and sampler for Qwen3.5-4B and starts Blaxel sandboxes.
The example asks the model to solve the [hill_climb task](../../../tasks/hill_climb/).
The program writes the reply to `/app/answer.txt` in the sandbox. Harbor uses the
task's verifier to score that file.

Use the `loops deactivate` command in the run log when you finish. The dedicated
trainer and sampler continue to bill until you deactivate the run.

## Connect your agent

Set `agents[].kwargs.command` in [job_blaxel.yaml](job_blaxel.yaml) to the command
that starts your program. List the executable and each argument as separate items.
Paths that start with `./` or `../` resolve relative to [local_agent.py](local_agent.py).

For each trial, `LocalAgent` sets these variables in the program's environment.

- `OPENAI_BASE_URL` gives the gateway's base URL, which already ends in `/v1`.
- `OPENAI_API_KEY` gives the key for this attempt. The gateway uses it to link model
  calls to the attempt.
- `OPENAI_MODEL` gives the model name to send with each request.
- `AGENT_INSTRUCTION` gives the task text.
- `BLAXEL_SANDBOX_NAME`, `BL_REGION`, and Blaxel credentials give the program access to the sandbox.

Use the supplied URL, key, and model name with any client that supports the OpenAI
Chat Completions API. For example, install `openai` in your agent's Python
environment. Set the command to use that environment's Python executable. Use
this function to request a reply.

```python
import os

from openai import OpenAI


def ask(instruction: str) -> str:
    with OpenAI(
        base_url=os.environ["OPENAI_BASE_URL"],
        api_key=os.environ["OPENAI_API_KEY"],
        timeout=120,
        max_retries=0,
    ) as client:
        completion = client.chat.completions.create(
            model=os.environ["OPENAI_MODEL"],
            messages=[{"role": "user", "content": instruction}],
        )
    return (completion.choices[0].message.content or "").strip()
```

Pass `os.environ["AGENT_INSTRUCTION"]` to `ask`. The bundled
[agent_program.py](agent_program.py) sends the same request over HTTP with Python's
standard library.

For a multi-turn agent, send the message history on each request. Send a stable
`X-Loops-Conversation-Id` header for the requests in one conversation. The gateway
can then extend the exact sampled token sequence when you send its assistant
messages back. See [requests and conversations](../../../docs/reference/model-access.md#requests-and-conversations).

## Sandbox access and trial logs

`LocalAgent` requires a Harbor environment that supplies `usage_environment()`.
The cookbook's Blaxel and Daytona environments supply it. Use Blaxel with the
bundled program because the program writes to the sandbox through the Blaxel SDK.

Check `process.log` in the trial's agent logs for the end of the program's standard
output and standard error. `LocalAgent` records the exit status or signal as
`agent_exit` in the trial's metadata. See the [Harbor reference](../../../docs/reference/harbor.md)
for how Harbor handles failed trials.
