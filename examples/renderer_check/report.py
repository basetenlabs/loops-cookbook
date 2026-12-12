"""Tabulate a renderer check run from its recorded transcripts and samples.

    uv run python examples/renderer_check/report.py runs/renderer-check/<run dir>

For every tool call the transcripts hold the raw text the model wrote, the arguments
the agent received and the call's status. The report counts, per tool and argument:

- the status of every call, and whether the turn's native message was kept
  (a turn with a non-ok call whose message was kept continued the episode);
- how each argument arrived: its JSON kind, and for strings whether it is byte
  identical to the raw text between the template's markers, including any leading or
  trailing whitespace, versus stripped or otherwise changed; a pair written in the
  raw text that the renderer did not deliver is reported as dropped;
- the rewards per task, so a renderer that mangles arguments shows up as failed tasks;
- the images the model was sent, by the role of the message that held them, and how
  many turns added an image after an earlier turn of the same conversation.

From the trained steps it checks the bridge: training chains each rollout's turns by
exact token prefix, and a rollout with more than one chain did not continue from the
sampled tokens.
"""

from __future__ import annotations

import html
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Each template's pairs are read from the call's raw text the way its renderer reads
# them. GLM writes <arg_key>k</arg_key><arg_value>v</arg_value>.
_GLM = re.compile(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)
# Qwen and Nemotron write <parameter=k>v</parameter> with one newline after the opener
# and one before the closer, which the renderer removes along with any whitespace after
# the ``=``; the value is what lies between those.
_XML = re.compile(r"<parameter=\s*([^>]+)>\n?(.*?)\n?</parameter>", re.DOTALL)
# Muse Spark writes <atem:parameter name="k">v</atem:parameter> with the name HTML
# escaped; a value ends only at a closer followed by the next parameter or the
# invocation's end.
_MUSE = re.compile(
    r'<atem:parameter name="([^"]*)">(.*?)</atem:parameter>'
    r'(?=\s*(?:<atem:parameter name="|</atem:invoke>|\Z))',
    re.DOTALL,
)
# DeepSeek-V4.1 writes <｜DSML｜ parameter name="k" string="true|false">v</｜DSML｜ parameter>,
# with each value exactly as written.
_DSML = re.compile(
    r'<｜DSML｜ parameter name="([^"]*)" string="(?:true|false)">(.*?)</｜DSML｜ parameter>',
    re.DOTALL,
)
# Kimi K3 writes <|open|>argument key="k" type="t"<|sep|>v<|close|>argument<|sep|> with
# the key's & and " escaped; a value ends only at a close followed by the next argument
# or the call's end.
_KIMI = re.compile(
    r'<\|open\|>argument key="([^"]*)"[^<]*?<\|sep\|>(.*?)<\|close\|>argument<\|sep\|>'
    r"(?=\s*(?:<\|open\|>argument |<\|close\|>call<\|sep\|>|\Z))",
    re.DOTALL,
)
# Or the whole arguments as one <|open|>json type="object"<|sep|>{...}<|close|>json<|sep|>.
_KIMI_JSON = re.compile(
    r"<\|open\|>json[^<]*?<\|sep\|>(.*)<\|close\|>json<\|sep\|>\s*<\|close\|>call<\|sep\|>",
    re.DOTALL,
)

# Qwen3.5 and Nemotron templates write these spellings; Qwen3.8 writes them at times.
_PYTHON_SCALARS = {"True": True, "False": False, "None": None}


def _json_entries(text: str) -> dict[str, str]:
    """A whole-arguments JSON object's entries as written: a string as its text, any
    other value as its JSON, which ``arrival`` compares as JSON."""
    try:
        whole = json.loads(text)
    except ValueError:
        return {}
    if not isinstance(whole, dict):
        return {}
    return {
        str(key): value if isinstance(value, str) else json.dumps(value)
        for key, value in whole.items()
    }


def written(raw: str) -> dict[str, str]:
    # A Kimi call is told by its own opening marker, since its values may quote any
    # other model's markup.
    if raw.lstrip().startswith("<|open|>call"):
        if block := _KIMI_JSON.search(raw):
            return _json_entries(block[1])
        pairs = _KIMI.findall(raw)
        return {key.replace("&quot;", '"').replace("&amp;", "&"): value for key, value in pairs}
    # Inkling 2 writes the whole call as one JSON object, {"name": ..., "args": {...}}.
    if raw.lstrip().startswith("{"):
        try:
            call = json.loads(raw)
        except ValueError:
            call = None
        if isinstance(call, dict) and isinstance(call.get("args"), dict):
            return _json_entries(json.dumps(call["args"]))
    if pairs := _GLM.findall(raw):
        return {key.strip(): value for key, value in pairs}  # the renderer strips a key
    if pairs := _XML.findall(raw):
        return dict(pairs)
    if pairs := _DSML.findall(raw):
        return dict(pairs)
    return {html.unescape(key): value for key, value in _MUSE.findall(raw)}


def kind(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    return "object"


def arrival(value: object, text: str | None) -> str:
    if text is None:
        return "raw text not found"
    if isinstance(value, str):
        if value == text:
            return "verbatim" + (" (edge whitespace)" if text != text.strip() else "")
        if value == text.strip():
            return "STRIPPED"
        return "CHANGED"
    try:
        wrote = json.loads(text)
    except ValueError:
        if text.strip() not in _PYTHON_SCALARS:
            return f"typed {kind(value)} from non-JSON text"
        wrote = _PYTHON_SCALARS[text.strip()]
    same = json.dumps(wrote, sort_keys=True) == json.dumps(value, sort_keys=True)
    return f"typed {kind(value)}" if same else f"typed {kind(value)} MISMATCH"


def main(run_dir: Path) -> None:
    statuses: Counter[tuple[str, str, bool]] = Counter()
    arrivals: Counter[tuple[str, str, str]] = Counter()
    examples: dict[str, list[str]] = defaultdict(list)
    tool_names: Counter[str] = Counter()
    images: Counter[str] = Counter()
    later_image_turns = 0
    turns = calls = 0
    for path in sorted((run_dir / "transcripts").glob("*.json")):
        record = json.loads(path.read_text())
        for turn in record["turns"]:
            # A turn records the messages beyond the turn it extends, so each image
            # counts once.
            added = Counter(
                message.get("role")
                for message in turn.get("messages") or []
                if isinstance(message.get("content"), list)
                for part in message["content"]
                if isinstance(part, dict) and part.get("type") == "image"
            )
            images.update(added)
            later_image_turns += bool(added and turn.get("extends"))
            parsed = (turn.get("reply") or {}).get("parsed") or {}
            turn_calls = parsed.get("tool_calls") or []
            if not turn_calls:
                continue
            turns += 1
            kept = parsed.get("native_message") is not None
            for call in turn_calls:
                calls += 1
                name = call.get("name") or "<no name>"
                tool_names[name] += 1
                statuses[(name, str(call.get("status")), kept)] += 1
                arguments = call.get("arguments")
                if not isinstance(arguments, dict):
                    arrivals[(name, "<arguments>", f"not a mapping: {kind(arguments)}")] += 1
                    continue
                texts = written(call.get("raw") or "")
                for key in texts.keys() - arguments.keys():
                    arrivals[(name, key, "DROPPED")] += 1
                    if len(examples["DROPPED"]) < 5:
                        examples["DROPPED"].append(
                            f"{name}.{key}: raw={texts[key]!r} not delivered"
                        )
                for key, value in arguments.items():
                    how = arrival(value, texts.get(key))
                    arrivals[(name, key, how)] += 1
                    odd = how.isupper() or "MISMATCH" in how or "not found" in how
                    if odd and len(examples[how]) < 5:
                        examples[how].append(f"{name}.{key}: raw={texts.get(key)!r} got={value!r}")
    print(f"run: {run_dir.name}")
    print(f"turns with tool calls: {turns}; calls: {calls}")
    print("\nstatus per tool (native message kept?):")
    for (name, status, kept), count in sorted(statuses.items()):
        print(f"  {count:5d}  {name:14s} {status:20s} kept={kept}")
    print("\nhow arguments arrived:")
    for (name, key, how), count in sorted(arrivals.items()):
        print(f"  {count:5d}  {name}.{key}: {how}")
    for how, lines in examples.items():
        print(f"\n{how}:")
        for line in lines:
            print("  " + line)

    if images:
        sent = ", ".join(f"{count} in {role} messages" for role, count in sorted(images.items()))
        print(f"\nimages: {sent}; {later_image_turns} turns added an image after an earlier turn")

    rollouts = run_dir / "rollouts.jsonl"
    if rollouts.exists():
        rewards: dict[str, list[float]] = defaultdict(list)
        for line in rollouts.read_text().splitlines():
            row = json.loads(line)
            rewards[str(row.get("task_id"))].append(float(row.get("reward") or 0.0))
        print("\nsolved per task (a solved rollout scores above 0):")
        for task, values in sorted(
            rewards.items(), key=lambda item: int(item[0]) if item[0].isdigit() else 0
        ):
            solved = sum(value > 0 for value in values) / len(values)
            print(f"  task {task:3s}: {solved:.2f} over {len(values)}")

    # Training joins each rollout's generations into chains, where a generation joins
    # one only if its prompt is the earlier prompt and completion token for token. A
    # rollout with more than one chain is forked: some turn did not continue from the
    # sampled tokens. Only trained rollouts are chained.
    steps = run_dir / "steps.jsonl"
    rows = [json.loads(line) for line in steps.read_text().splitlines()] if steps.exists() else []
    if not rows:
        print("\nbridge: no step trained, so no generation was checked against the sampled tokens")
        return
    generations = sum(int(row.get("trajectory/generations", 0)) for row in rows)
    forked = sum(int(row.get("trajectory/forked_rollouts", 0)) for row in rows)
    datums = sum(int(row.get("train/datums", 0)) for row in rows)
    print(
        f"\nbridge: {len(rows)} trained steps, {generations} generations in {datums} "
        f"sequences; {forked} rollouts forked from the sampled tokens"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
