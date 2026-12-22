# Renderer extensions

This directory holds the cookbook's own renderers. Each one subclasses a renderer from
Prime Intellect's `renderers` package, which this file calls Prime, and changes only
what Prime gets wrong for one model. `COOKBOOK_RENDERERS` in `llm/factory.py` selects
them by the tokenizer's name. This file is for maintainers. It says how each extension
is built and how to keep it correct. To find out which renderer a model needs and how
to select it, see
[docs/reference/renderers.md](../../../../docs/reference/renderers.md).

## GLM-5.3 and GLM-5.4-OPD (`glm53.py`)

The GLM-5.3 extension renders GLM-5.3, GLM-5.3-Flash and GLM-5.4-OPD so that the tokens
match each model's Hugging Face chat template. GLM-5.4-OPD ships the same tokenizer as
GLM-5.3-Flash and a semantically identical chat template. Prime has its own GLM-5.3 and
GLM-5.3-Flash renderers. On `renderers` 0.2.0, they differ from the template and the
image processor in two ways, and each one changes the tokens that train:

- They strip the whitespace around reasoning. The template renders
  `<think>\nplan\n</think>`, and Prime renders `<think>plan</think>`.
- Prime's Flash renderer writes one `<|image|>` per image and leaves the inference
  engine to expand it. The trainer needs the expanded form, one `<|image|>` per
  vision token, which the extension renders as the Hugging Face processor does.

Before 0.2.0, Prime also declared tools that have `defer_loading` set, and it rendered
a tool message holding several results as one empty `<tool_response>`. Version 0.2.0
matches the template on both. The extension's overrides for them now give the same
tokens as Prime.

The extension subclasses Prime's GLM-5.1 renderer, because Prime had no GLM-5.3
renderer when the extension was written. From GLM-5.1 it gets the completion parser,
the stop tokens and the bridge. The bridge extends the sampled tokens with new messages
and doesn't render the history again. The extension's overrides add the GLM-5.3 rules:
the reasoning-effort prefix, the thinking format, the tool declarations and the tool
results.

GLM-5.3 orders the results in a tool message by the IDs of the calls that the
previous assistant turn made. Before the bridge runs, `prepare_extension` reads those
IDs and orders only the new tool results. If an ID is missing, duplicated or matches
no call, the results keep the order they came in, as in the Hugging Face template.
This step reads the previous assistant turn but doesn't render it again. The cookbook
calls `prepare_extension` with the history it already keeps, so an agent doesn't call
it.

`tests/contracts/test_glm53_renderer.py` and `tests/contracts/test_glm53_images.py`
pin the reference template revision. They compare the extension's tokens with the
Hugging Face template and processor, and they test the bridge.

## Kimi K3.1 Pro (`kimi_k3.py`)

Kimi K3.1 Pro ships no Jinja chat template. Its `apply_chat_template` runs
`encoding_k3.py` from the model's repository. Prime has no renderer for this format, so
the extension writes the same tokens natively, as Prime's renderers do for other
models. Kimi K3 uses the same encoder and vocabulary, but the cookbook selects the
extension only for K3.1 Pro, the model it is tested against.

The format is a tag envelope. A tag opens as `<|open|>name attrs<|sep|>` and closes as
`<|close|>name<|sep|>`, and every message ends in `<|end_of_msg|>`, which is also the
stop token. The encoder encodes these markers as control tokens and every piece of text
on its own, with control tokens off. So text that quotes a marker decodes to the same
string as the marker. The parser therefore reads a reply by token ID, and only a
control token opens or closes a tag.

An assistant turn holds a `think` channel, a `response` channel and any calls in a
`tools` channel. Each argument carries the type the model gave it. A `string` argument
is its text as written. Any other argument is the JSON it holds, or its text where it
is not JSON, for the tool to judge. A call may instead hold a `json` block with the whole
arguments object. A call is read whole or reported. One cut off is `unclosed_block`,
and one holding anything but complete, distinctly keyed arguments is
`malformed_structure`.

The encoder keeps every turn's reasoning, so the extension never drops it. Tool results
are ordered by the previous turn's call IDs, as the encoder orders them. The format
writes no call IDs, so the client supplies them. A result without a name takes
the name of the call in its position. Before the bridge runs, `prepare_extension`
applies that ordering to the new results. The bridge keeps the sampled turn, adds
`<|end_of_msg|>` to a turn cut off at the token limit, and declines unless every new
message is a tool result or a user or system message.

The tokenizer runs code from the repository, so `llm/factory.py` loads it only at the
pinned commit in `TRUSTED_TOKENIZER_REVISIONS`. To move to a new commit, read the new
`tokenization_kimi.py` and `encoding_k3.py`, update the pin, and run the contract tests.

The extension renders text only. The model's processor writes an image as one
`<|media_pad|>`, which the inference engine expands, so the trainer's token count would
not match.

`tests/contracts/test_kimi_k3_extension.py` compares prompts, histories, the tokens the
model generates, the bridge and parsed replies with the encoder's own tokens, under
each option.

## Muse Spark Open (`muse_spark.py`)

Prime has no renderer for Muse Spark Open's format. The extension is the cookbook's own
renderer, written from the model's chat template at the pinned revision. It writes the
template's text in Python and tokenizes it in one pass, as the template's text is
tokenized. The template escapes every piece of caller text, so each control token in
that text is one the template wrote. Each token belongs to the message that wrote it,
and the tokens inside the template's generation tags are marked as sampled. Supervised
training reads that mask. A render is one tokenizer call and keeps no state, so the
renderer runs on a `RenderPool`'s threads and pickles for SFT's rendering workers.

An assistant turn is a run of messages, each written as
`<|start|>assistant to=<recipient><|message|>...`. The parser reads each message by its
recipient. A message to `self` is reasoning. A message to `commentary` or `user` is
text. A message to any other recipient is one tool call, written as
`<atem:function_calls>`. The template's examples name calls `tool.function`, so for a
tool without a namespace the parser reads a doubled name such as `bash.bash` as `bash`.

The template also takes tool namespaces, such as
`{"type": "namespace", "name": "shell", "tools": [<function tools>]}`. It declares the
namespace's function `run` as `shell.run`, and the model calls it by that name. The
parser keeps the name `shell.run`, as vLLM's Muse tool parser does, and types the
arguments by `run`'s parameters. A call to a function outside its namespace, such as
`run` alone, is an unknown tool. Each name the model calls must be declared once, so
the renderer refuses two declarations that the model would call by the same name.

Namespaces reach the renderer through direct model access and SFT. The OpenAI HTTP
gateway takes function tools only, and refuses a namespace with a 400.

The parser reads arguments as the template wrote them, using `arguments.py`. The
template writes a string or a number as it is, and a boolean, null, list or object as
JSON. Text that no declared type can read stays the text. The parser reports a call message
as malformed, instead of reading part of it, unless the message is exactly one block
holding one invocation whose parameters are complete and distinctly named.

The bridge keeps the sampled turn as it was and writes the new messages as the template
does. A turn cut off at the token limit gets the `<|eot|>` that ends a turn, as Prime's
renderers close one. The bridge declines unless every new message is a tool result or
a user, system or developer message. When it declines, the whole conversation is
rendered again.

The template writes each tool result under its tool's name, which it finds through the
result's `tool_call_id`, taking the last call with that ID in the conversation. Before
the bridge runs, `prepare_extension` names each result the same way. A result whose
ID matches no call is written under its ID, as the template writes it, and one with
neither a name nor an ID declines the bridge.

Text the model writes without a recipient is no message the template writes, so the
parser reports it as a `malformed_structure` call. The reply then has no message, and
the next turn extends its sampled tokens.

The cookbook selects this renderer for Muse Spark Open NVFP4 by the tokenizer's name.
`renderer_chat_template_kwargs` takes the template's options: `reasoning_effort`,
`cutoff_date`, `current_date` and `deferred_render_mode`. Any other key is refused. The
template sets `current_date` to today by default. The renderer fixes that date when it
is built, so set it to keep the prompt the same across restarts.

The renderer sets `supports_structured_outputs = False`, so the client refuses a
generation with `structured_outputs` or a JSON `response_format`. vLLM's Muse reasoning
parser never starts a structured output's grammar on an answer to the user, so the
sampler would leave the answer unconstrained.

`tests/contracts/test_muse_spark_rendering.py` renders hundreds of random conversations,
which reach every branch of the template, and compares the tokens and the sampled mask
with the template's own. `tests/contracts/test_muse_spark_extension.py` pins the
template, and compares the bridge with it and tests parsing. The repo is gated, so
the tests skip unless `LOOPS_MUSE_TOKENIZER_CACHE` points at a hub cache that holds the
pinned snapshot, or `LOOPS_DOWNLOAD_CONTRACT_MODELS=1` downloads it with an `HF_TOKEN`
that has access.

## DeepSeek-V4.1-Flash, -1017 and -1214 (`deepseek_v41.py`)

This extension renders all three DeepSeek-V4.1 checkpoints as their reference formats
do. Prime 0.2.0 has a renderer for DeepSeek-V4 only. V4.1 changed four things that
change the tokens:

- The tool-call tags have a space after `｜DSML｜`, as in `<｜DSML｜ calls>`.
- The prompt opens with `<｜System｜>` in thinking mode, or when the first message is a
  system message.
- The reasoning effort is a number from 1 to 100, written as `Reasoning Effort: 75 (...)`.
- Images render as `<｜deepseek_image｜>`.

So the extension doesn't subclass Prime's V4 renderer. It renders the prompt text itself
and uses Prime only for the result types, `trim_to_turn_close` and the V4 grammar
transitions. Its response parser requires the `｜DSML｜` control token ID for structural
DSML delimiters, matching vLLM's `deepseek_v41` parser so ordinary-token spellings quoted
in assistant text stay literal. `DeepSeekV41Renderer` serves V4.1 and 1017 and tokenizes
the rendered text in one pass, as `apply_chat_template` does. `DeepSeekV41Renderer1214`
subclasses it and tokenizes literal slices through a copy of the fast tokenizer backend
with `added_tokens` removed, emitting control token IDs only for template markers,
expanded image placeholders and the eight grounding markers in assistant text. That
matches the 1214 repository's authoritative `encoding/encoding.py` (`tokenize_prompt`).

The extension renders what agents send, and it refuses the rest instead of copying
every quirk of the template. It refuses these inputs:

- a system message after the first one, which Prime's V4.1 work also refuses;
- an image in a system or assistant message, which the Qwen renderers also refuse;
- tool-call arguments given as a JSON string, which the 1017 and 1214 templates also refuse;
- a tool message without content, and the template's own message keys, such as `task`.

Its options are one pydantic config, as GLM-5.3's are. They are `enable_thinking`,
`drop_thinking` and `reasoning_effort`. All three templates read these names, and all
three give `low`, `high` and `max` the same budgets.
Prime's open PR for V4.1 (PrimeIntellect-ai/renderers#192) has no tool calls, no images
and no bridge. When a Prime release has a V4.1 renderer that matches the template,
compare it with this extension.

The checkpoints differ in when a turn starts. The template drops the reasoning of
assistant messages before the last turn, unless the conversation declares tools or
`drop_thinking` is false. V4.1 starts a turn at every user message, and a message that
holds only tool results counts as one. 1017 and 1214 start a turn only at a user message
that holds text or an image. So without tools, 1017 and 1214 keep the reasoning of an
agent's tool calls, and V4.1 drops it at the first tool result.

The template writes one `<｜deepseek_image｜>` for each image, and the engine expands it.
The trainer needs the expanded form. The checkpoints ship no image processor, so
`image_tokens` counts each image from its size, as the trainer's
`deepseek_v41_image_tokens` does. The start, the end and the newline after each row all
use the same token, so an image is one run of `<｜deepseek_image｜>`.

The bridge extends the sampled tokens with the new messages. It declines when a full
render would drop the sampled reasoning, which happens in thinking mode with
`drop_thinking` on, no tools, and a new message that starts a turn. Before the bridge
runs, `prepare_extension` sorts new tool results into the order of the previous
assistant's calls, as the template does.

The parser reads each argument by the `string=` flag that the template writes. A
`string="true"` value comes back exactly as written. Any other value comes back as its
JSON, or as its text when it isn't JSON, for the tool to judge. A call to a tool that
isn't declared is `unknown_tool`, and it keeps its message.

`tests/contracts/test_deepseek_v41_extension.py` pins all three checkpoint revisions. It
compares prompts with each template under every option, compares 1214 against
`encoding/encoding.py`'s `tokenize_prompt`, and compares images with the template after
expansion. It also tests the bridge against a full render, and the parser against what
the template wrote. `tests/unit/llm/test_deepseek_v41.py` checks the image token counts
against the trainer's own cases.

## Tool arguments as the template wrote them (`arguments.py`)

Prime's parsers strip every argument value before they type it. File text loses its
indentation and final newline, while the call still reports `ok`. Prime's parsers also
mark a call `invalid_json` when a value is not the JSON its schema asks for, or when an
untyped value is not JSON. The GLM-5.3, Qwen3.6, Qwen3.8, Qwen4, Nemotron and opt-in Qwen3.5
extensions read each argument back as the chat template wrote it instead.

Every template writes a string as it is. GLM-5.3, Qwen3.6 and Qwen3.8 write any other
value as JSON. Qwen3.5 and Nemotron 3 write other values with Jinja's `string` filter, which gives
`True` and `None`. The schema therefore says which the template would have written. JSON
the schema accepts is that value. JSON it refuses is still that value where the schema
admits no string, since the template then wrote JSON, and the tool refuses its content;
where the schema admits a string, the text is the string. A JSON string is never used.
Text that isn't JSON, and an untyped value, stay the text, except that `True`, `False`
and `None`, which a model writes under a JSON template too, are read where the schema
admits no string. A `$ref` is followed within the tool's parameters, which is how
pydantic writes an enum or a nested model.

Each extension declares `reads_calls_whole`: a block is read whole or reported, never
in part, so a call keeps its message in history whatever its status. Its status is
`unknown_tool` when tools are declared and none of them has the call's name. Only a
call that was cut off, broke its structure or has no name loses its message. Prime's
own parsers can read part of a block they mark `invalid_json` or `unknown_tool`, so for
a model on one of them only an `ok` call keeps its message.

`tests/contracts/test_tool_argument_round_trip.py` renders random arguments through each
real template and parses them back. Each family's contract tests have a
`test_prime_still_strips...` test, which fails once Prime keeps values whole. When that
happens, remove the overrides.

## Qwen3.6 and Qwen3.8 (`qwen36.py`)

Prime's Qwen3.6 and Qwen3.8 renderers match their templates. The extension subclasses
each one and changes only how a call's arguments are parsed, as described above. It
reads booleans and null as JSON, because those templates write every non-string value
with `tojson`. The cookbook selects these renderers for the Qwen3.6 and Qwen3.8 models
that Loops serves, so a config needs only the model.

`tests/contracts/test_tool_argument_round_trip.py` pins both tokenizers. The image and
text contract tests that run on them check the rendering, which the extension leaves
unchanged.

## Qwen4 (`qwen4.py`)

Qwen4 ships no Jinja chat template. Its `apply_chat_template` runs `encoding_qwen4.py`
from the model's repository, as Kimi K3.1 Pro's does. Prime's Qwen4 renderer writes
the same tokens, including images, so the extension subclasses it and changes only how
a call's arguments are parsed. The encoder writes a string argument as it is and any
other value as JSON, so the extension reads arguments as the Qwen3.6 extension does.

The tokenizer runs code from the repository, and Prime pins the reviewed commit in its
`TRUSTED_REVISIONS`. `load_tokenizer` in `llm/factory.py` loads every repo that Prime
pins through Prime's own loader. Qwen4 needs that loader for two reasons. The
cookbook's transformers can't build Qwen4's model config. The tokenizer code also
names `xgrammar`, which only SGLang uses and the cookbook doesn't install. To move to a
new commit, move to the Prime release that pins it, and run the contract tests.

Qwen4 sorts consecutive tool results by the IDs of the calls that the previous
assistant turn made. Prime's bridge declines several new tool results unless it gets
those IDs. `PrimeRenderer.bridge` passes them, from the previous assistant message, to
every Prime renderer that sets `supports_previous_tool_call_ids`. The client
assigns the IDs because Qwen4 writes none. If you use the renderer directly and pass
a turn without IDs, the adapter passes an empty list. Both the full render and the
bridge then keep the results in the order you gave them.

Because Qwen4 can emit tool results in a different order from the history, their
images can come out of history order too. Prime's `mm_items` hold processed pixels,
not image parts. So `PrimeRenderer` pairs placeholders with image parts in the order
from Prime's public `renderers.base.render_order`, for full renders and bridges.

The FP8 repository ships the same tokenizer and processor files as the BF16 one, so
both use this renderer.

`tests/contracts/test_tool_argument_round_trip.py` renders random arguments through the
pinned encoder and parses them back. `tests/contracts/test_render_pool.py` checks that
the renderer keeps no state without images, which `POOLED_WITHOUT_IMAGES` relies on.
`tests/contracts/test_qwen4_images.py` checks that image bytes stay on their own
placeholders when tool results arrive out of call order, and that a parsed turn with
several calls bridges to the same tokens as a full render.

## Inkling 2 (`inkling2.py`)

Prime's Inkling 2 renderer matches the template for Inkling 2 Small, its MXFP8
checkpoint and Inkling 2 Mini, which share one template and tokenizer. Its prompts come
from the template itself, and it marks each message's tokens by rendering the message
alone. Prime builds it on its generic `DefaultRenderer`, which the cookbook refuses from
auto-detection, so the extension selects it by name.

The template names a tool result without a `name` after every call with its
`tool_call_id`, joined in order. Prime's bridge sees only the new messages, so before
it runs, `prepare_extension` names each such result from the earlier calls, as the
template does. A result whose ID matches no call still renders in full.

The template writes message text as it is, so vLLM reads `<|end_message|>` in a message
as the control token. Prime writes such text as ordinary tokens, so a served Inkling 2
and training read it differently.

Prime's renderer is text-only, but the model reads images in user and tool messages.
The template writes an image as `<|content_image|><|unused_200054|><|end_message|>`, and
the inference engine widens that one pad to one per 40-pixel patch,
`ceil(width / 40) * ceil(height / 40)` of them, without resizing. So the extension
subclasses Prime's renderer, lets it render the template's tokens, and widens each
image's pad to that count, in a full render and in the bridge. An image elsewhere is
refused, as the template refuses it.

Prime's renderer encodes text that spells a control token with `split_special_tokens`
on, and the rest with it off. transformers keeps that setting on the tokenizer, so two
threads encoding at once can split a control token. A `RenderPool` keeps Inkling 2 and
Inkling on the loop for that reason.

`tests/contracts/test_inkling2_renderer.py` checks prompts at each reasoning effort,
the training mask, parsed replies, rendering back and the bridge against the template.
Its image tests compare prompts, training masks and bridges with the template's tokens,
each pad widened as the engine widens it, and check each image's bytes and token count.

## Qwen3.5 tool-call parsing (`qwen35.py`)

The Qwen3.5 extension is opt-in. It renders exactly as Prime's Qwen3.5 renderer does,
and it changes only how tool calls are parsed, as described above. The template writes
`<parameter=NAME>`, and the vLLM Qwen3 parser also accepts whitespace after `=`. Prime
puts that whitespace in the parameter name, so the extension removes it. Use the
extension with the model's own tokenizer.

The extension still refuses malformed or ambiguous calls. For example, it reports
tool-call markup inside a parameter value as `malformed_structure`. In well-formed
markup, the extension keeps tool and parameter names exactly as the model wrote them.
The raw text and the token spans stay as they were sampled.

`tests/contracts/test_qwen35_extension.py` runs the extension on the Qwen3.5-9B
tokenizer at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`.

## Nemotron 3 Ultra and 3.5 Super VL (`nemotron.py`)

For text, Nemotron 3.5 Super VL's chat template is Ultra's: the same reasoning format
and the same options, `enable_thinking`, `truncate_history_thinking` and
`medium_effort`. Super VL adds images. Prime has no renderer that matches it:

- Prime maps only the early-access Super checkpoint, not the published ones, to its
  Nemotron 3.5 renderer.
- That renderer was written for 3.5 Lightning, whose template has no
  `medium_effort`, so its config has none.
- It writes an image that follows text with no separator. The template puts a
  newline between them.
- Its bridge declines whenever earlier image data is passed or a new message holds an
  image, so a conversation with images renders in full every turn.

`super_vl` subclasses Prime's Nemotron 3.5 renderer for its image processing. It takes
Ultra's config, and it renders each message's text and images as the template's
`render_content` does. The image processor expands each `<image>` into `<img>`, then
one `<image>` per vision token, then `</img>`, as Prime's renderer does.

Both renderers bridge where Prime's decline. Under `medium_effort`, Prime's Ultra
bridge declines, because a new user message would move the hint off the rendered
prompt. When no user message is added, the hint stays where it was, and the new
turns' tokens are those of the same renderer without the hint, so the extension
bridges through that renderer. Super VL bridges with images too. The template numbers
images within one message, so the new turns' tokens don't depend on earlier images.
Its bridge renders the new messages' images and reports the earlier images'
placeholders ahead of them.

`ultra` is Prime's Ultra renderer with that bridge change and the argument reading
described above. The cookbook also selects it for Ultra FP8 and NVFP4, because their
templates match Ultra BF16's byte for byte. Without that selection, Prime would give
NVFP4 its `DefaultRenderer`.

`nano_super` is Prime's Nemotron 3 renderer, which serves Nano and Super, with only the
argument reading added. The cookbook selects it for Nano 30B and Super 120B BF16.

`tests/contracts/test_nemotron_extension.py` pins Ultra BF16 and Super VL BF16. It
also pins Super VL NVFP4's processor, because that checkpoint ships its own processor
config. The tests compare prompts with the template under every combination of the
three options. They compare images with each checkpoint's processor, and bridged turns
with the whole conversation rendered by the template.

## When you change the Prime pin

The extensions use private Prime methods and constants, and a Prime release can
change them without notice. Before you change the `renderers` pin, run the contract
tests above on the new version. The tests skip unless they can get the pinned
tokenizers, so set `LOOPS_DOWNLOAD_CONTRACT_MODELS=1` to download them, as CI does:

```sh
LOOPS_DOWNLOAD_CONTRACT_MODELS=1 uv run --all-extras pytest tests/contracts
```

If Prime fixes one of the differences above, remove the override that corrects it.
If Prime fixes all of a model's differences, remove the model's entries from
`COOKBOOK_RENDERERS` in `llm/factory.py`, so that auto-detection selects Prime's
renderer again. For GLM-5.3, also remove its entry from `_REFUSED_PRIME_RENDERERS`.
