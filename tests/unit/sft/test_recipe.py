"""``train``: telemetry around an SFT run."""

import asyncio
import logging

import pytest

from loops_cookbook import telemetry
from loops_cookbook.cli import ConfigSource
from loops_cookbook.sft import recipe
from loops_cookbook.sft import run as run_module

from .conftest import ChatRenderer


class Interrupted:
    """Metrics whose start is interrupted, as by a Ctrl-C during `wandb.init`."""

    def __init__(self, config, group):
        pass

    async def start(self):
        raise asyncio.CancelledError

    async def close(self):
        pass


async def test_the_runs_log_names_where_its_config_came_from(
    sft_config, monkeypatch, tmp_path, caplog
):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(telemetry, "Metrics", Interrupted)
    monkeypatch.setattr(run_module, "build_renderer", lambda config: ChatRenderer())
    source = ConfigSource.of(tmp_path / "config.toml", (tmp_path / ".env",))
    with pytest.raises(asyncio.CancelledError):
        await recipe.train(sft_config(), source=source)
    (log,) = (tmp_path / "runs").glob("*/run.log")
    assert all(line in log.read_text() for line in source.describe())


async def test_metrics_interrupted_while_starting_are_still_closed(sft_config, monkeypatch):
    """`wandb.init` takes seconds; a Ctrl-C landing in it must not leave a remote run open."""
    closed = []

    class Metrics:
        def __init__(self, config, group):
            pass

        async def start(self):
            raise asyncio.CancelledError

        async def close(self):
            closed.append(True)

    monkeypatch.setattr(telemetry, "Metrics", Metrics)
    monkeypatch.setattr(run_module, "build_renderer", lambda config: ChatRenderer())
    with pytest.raises(asyncio.CancelledError):
        await recipe.train(sft_config())
    assert closed


async def test_sft_check_asks_loops_capabilities_with_use_case_sft(
    sft_config, loops_capabilities, monkeypatch
):
    monkeypatch.setenv("BASETEN_API_KEY", "key")
    monkeypatch.delenv("LOOPS_BASE_URL", raising=False)
    monkeypatch.setattr(run_module, "build_renderer", lambda config: ChatRenderer())
    loops_capabilities.models = [
        {
            "model_name": "baselabs/groundhog-1",
            "max_seq_len": 131072,
            "max_enabled_seq_len": 131072,
            "max_context_length": 131072,
            "supports_vision_language": False,
            "enabled": True,
            "enablement_details": None,
        }
    ]
    report = await recipe.check(
        sft_config(model={"base_model": "baselabs/groundhog-1", "max_seq_len": 2048})
    )
    assert any(
        "Loops model: baselabs/groundhog-1; max_seq_len 2048 (enabled up to 131072)" in line
        for line in report.describe()
    )
    [request] = loops_capabilities.requests
    assert request.url.params["use_case"] == "sft"
