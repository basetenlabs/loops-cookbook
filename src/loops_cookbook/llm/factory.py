"""Select and build the run's renderer.

The renderer is the ``module:callable`` that ``[model] renderer`` names, when it is
set. Otherwise a model the cookbook renders gets the cookbook's renderer, and any other
model gets the renderer that Prime auto-detects.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import renderers
from renderers.base import TRUSTED_REVISIONS
from renderers.base import load_tokenizer as prime_load_tokenizer
from renderers.glm5 import GLM53Renderer

from loops_cookbook.evidence import JsonValue
from loops_cookbook.llm.prime import PrimeRenderer
from loops_cookbook.llm.rendering import Renderer, RenderingError
from loops_cookbook.settings import is_local_path

logger = logging.getLogger(__name__)

_EXTENSIONS = "loops_cookbook.llm.renderer_extensions"
_GLM53 = f"{_EXTENSIONS}.glm53:renderer"
_ULTRA = f"{_EXTENSIONS}.nemotron:ultra"
_SUPER = f"{_EXTENSIONS}.nemotron:nano_super"
_SUPER_VL = f"{_EXTENSIONS}.nemotron:super_vl"
_MUSE_SPARK = f"{_EXTENSIONS}.muse_spark:renderer"
_KIMI_K3 = f"{_EXTENSIONS}.kimi_k3:renderer"
_INKLING2 = f"{_EXTENSIONS}.inkling2:renderer"
_QWEN36 = f"{_EXTENSIONS}.qwen36:qwen36"
_QWEN38 = f"{_EXTENSIONS}.qwen36:qwen38"
_QWEN4 = f"{_EXTENSIONS}.qwen4:qwen4"
_DEEPSEEK_V41 = f"{_EXTENSIONS}.deepseek_v41:v41"
_DEEPSEEK_V41_1017 = f"{_EXTENSIONS}.deepseek_v41:v41_1017"
_DEEPSEEK_V41_1214 = f"{_EXTENSIONS}.deepseek_v41:v41_1214"

# The cookbook's renderer for each of these models, keyed by tokenizer name as Prime
# matches them. It is selected when [model] renderer is not set. Each renderer is
# tested against the model's own template, as renderer_extensions/README.md describes.
COOKBOOK_RENDERERS: dict[str, str] = {
    "zai-org/GLM-5.3": _GLM53,
    "zai-org/GLM-5.3-BF16": _GLM53,
    "zai-org/GLM-5.3-Flash": _GLM53,
    "zai-org/GLM-5.3-Flash-BF16": _GLM53,
    "zai-org/GLM-5.4": _GLM53,
    "baseten/GLM-5.4-OPD": _GLM53,
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16": _SUPER,
    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16": _SUPER,
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": _ULTRA,
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-FP8": _ULTRA,
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4": _ULTRA,
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16": _SUPER_VL,
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4": _SUPER_VL,
    "meta-models/Muse-Spark-Open-816B-A42B-NVFP4": _MUSE_SPARK,
    "moonshotai/Kimi-K3.1-Pro": _KIMI_K3,
    "thinkingmachines/Inkling-2-Mini": _INKLING2,
    "thinkingmachines/Inkling-2-Small": _INKLING2,
    "thinkingmachines/Inkling-2-Small-MXFP8": _INKLING2,
    "Qwen/Qwen3.6-27B": _QWEN36,
    "Qwen/Qwen3.6-35B-A3B": _QWEN36,
    "Qwen/Qwen3.8-27B": _QWEN38,
    "Qwen/Qwen4-35B-A3B": _QWEN4,
    "Qwen/Qwen4-35B-A3B-FP8": _QWEN4,
    "deepseek-ai/DeepSeek-V4.1-Flash": _DEEPSEEK_V41,
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": _DEEPSEEK_V41_1017,
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": _DEEPSEEK_V41_1214,
}

_BY_FOLDED_NAME = {name.casefold(): path for name, path in COOKBOOK_RENDERERS.items()}


def cookbook_renderer(tokenizer_name: str) -> str | None:
    """Return the cookbook's renderer for a tokenizer name, ignoring case as the Hub does."""
    return _BY_FOLDED_NAME.get(tokenizer_name.casefold())


# Prime renderers that do not match their model's template. When auto-detection picks
# one for a model not listed above, the cookbook refuses it and names the cookbook
# renderer to set.
_REFUSED_PRIME_RENDERERS: dict[type, str] = {GLM53Renderer: _GLM53}


def renderer_source(tokenizer_name: str, renderer: str | None) -> str:
    """Return where the renderer for a tokenizer comes from, as ``check`` and the run log say it."""
    if renderer:
        return renderer
    if (selected := cookbook_renderer(tokenizer_name)) is not None:
        return f"the cookbook's for {tokenizer_name}: {selected}"
    return "auto-detected by Prime"


def default_renderer(tokenizer, chat_template_kwargs: Mapping[str, JsonValue]) -> Renderer:
    return PrimeRenderer(
        renderers.DefaultRenderer(
            tokenizer,
            renderers.DefaultRendererConfig(**dict(chat_template_kwargs)),
        )
    )


# Repos whose tokenizer is Python in the repo itself, each with the commit whose code was
# reviewed. Only that commit's code runs. Prime pins the Kimi K2 family the same way.
TRUSTED_TOKENIZER_REVISIONS: dict[str, str] = {
    **TRUSTED_REVISIONS,
    "moonshotai/Kimi-K3.1-Pro": "d9e99b0792a5e93b78ea9bea62a68167e36ddd9e",
}

# Public Hugging Face tokenizer repositories for private base models whose tokenizer
# files are identical. Remove an entry once the model's own repository is public.
_PUBLIC_TOKENIZER_REPOS: dict[str, str] = {
    "zai-org/glm-5.4": "zai-org/GLM-5.3-Flash",
    "baseten/glm-5.4-opd": "zai-org/GLM-5.3-Flash",
}


def load_tokenizer(source: str) -> object:
    """Load the Hugging Face tokenizer at ``source``, a repo ID or a local directory.

    A private or gated repo authenticates with ``HF_TOKEN`` from the environment. A
    repo ID is refused when a directory of that name is in the current directory.
    Hugging Face would load the directory, so which one loads would depend on where the
    command runs. Name a directory with a path, as ``is_local_path`` defines one.

    A repo in ``TRUSTED_TOKENIZER_REVISIONS`` loads at its pinned commit, with that
    commit's own tokenizer code. Any other source runs no code from the repo. A repo
    that Prime pins loads through Prime's loader. Qwen4's tokenizer needs it, because
    transformers can't build Qwen4's model config, and the tokenizer code names
    ``xgrammar``, which the cookbook doesn't install. Prime's loader handles both.
    """
    if not is_local_path(source) and Path(source).is_dir():
        raise ValueError(
            f"tokenizer {source} names a Hugging Face repo, but a directory of that name "
            f"is here too. To use the directory, write ./{source}."
        )
    resolved = _PUBLIC_TOKENIZER_REPOS.get(source.strip().rstrip("/").casefold(), source)
    # Import this late, because transformers takes seconds to import and not every
    # caller needs it.
    from transformers import AutoTokenizer

    if resolved in TRUSTED_REVISIONS:
        return prime_load_tokenizer(resolved)
    revision = TRUSTED_TOKENIZER_REVISIONS.get(resolved)
    if revision is not None:
        return AutoTokenizer.from_pretrained(resolved, revision=revision, trust_remote_code=True)
    return AutoTokenizer.from_pretrained(resolved)


def create_renderer(
    model_name: str,
    *,
    tokenizer=None,
    tokenizer_source: str | None = None,
    load: Callable[[str], object] = load_tokenizer,
    chat_template_kwargs: Mapping[str, JsonValue] | None = None,
    renderer: str | None = None,
) -> Renderer:
    """Build the renderer for ``model_name``.

    The tokenizer is ``tokenizer`` when given, and ``load(tokenizer_source)``
    otherwise. ``tokenizer_source`` defaults to ``model_name``. It comes from the
    ``[model] tokenizer`` setting, for a model whose tokenizer is published under
    another name.

    ``renderer`` comes from the ``[model] renderer`` setting. It is a
    ``module:callable`` import path to a factory
    ``(tokenizer, chat_template_kwargs) -> Renderer``. Without it, a model in
    ``COOKBOOK_RENDERERS`` gets the cookbook's renderer, and Prime auto-detects a
    renderer for any other model from the tokenizer. Either way, the function logs the
    selected renderer and where its tokenizer came from. Check that line when you try
    a new model.
    """
    if tokenizer is None:
        origin = tokenizer_source or model_name
        tokenizer = load(origin)
    else:
        origin = "supplied by the caller"
    options = dict(chat_template_kwargs or {})
    tokenizer_name = getattr(tokenizer, "name_or_path", None) or ""
    selected = renderer or cookbook_renderer(tokenizer_name)
    if selected is None:
        inner = renderers.create_renderer(
            tokenizer, renderers.AutoRendererConfig(), chat_template_kwargs=options
        )
        if isinstance(inner, renderers.DefaultRenderer):
            raise ValueError(
                "Prime-RL's renderer auto-detection fell back to DefaultRenderer for "
                f"{model_name}. Set [model] renderer if the model needs a custom format, or "
                "select DefaultRenderer there if you want the generic format. "
                "See docs/reference/renderers.md."
            )
        replacement = next(
            (path for cls, path in _REFUSED_PRIME_RENDERERS.items() if isinstance(inner, cls)), None
        )
        if replacement is not None:
            raise ValueError(
                f"Prime-RL's renderer auto-detection picked {type(inner).__name__} for "
                f"{model_name}, which does not match the model's reference template. "
                f'Set [model] renderer = "{replacement}". See docs/reference/renderers.md.'
            )
        built = PrimeRenderer(inner)
    else:
        built = import_factory(selected)(tokenizer, options)
        for required in ("render", "parse", "stop_sequences"):
            if not hasattr(built, required):
                raise RenderingError(f"{selected} returned an object without {required!r}")
    logger.info(
        "Renderer for %s: %s (%s); tokenizer %s; images %s",
        model_name,
        describe(built),
        renderer_source(tokenizer_name, renderer),
        origin,
        "supported" if getattr(built, "supports_images", False) else "not supported",
    )
    return built


def describe(renderer: object) -> str:
    """Return the renderer's class name, looking through the Prime adapter."""
    inner = getattr(renderer, "_renderer", None)
    return type(inner).__name__ if inner is not None else type(renderer).__name__


def import_factory(path: str) -> Callable[[Any, Mapping[str, JsonValue]], Any]:
    """Import the ``module:callable`` named by ``[model] renderer``."""
    module_name, _, attribute = path.partition(":")
    if not module_name or not attribute:
        raise RenderingError(f"renderer must be 'module:callable', not {path!r}")
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise RenderingError(
            f"could not import renderer module {module_name!r}: {error}"
        ) from error
    factory = getattr(module, attribute, None)
    if not callable(factory):
        raise RenderingError(f"{path!r} is not a callable renderer factory")
    return factory
