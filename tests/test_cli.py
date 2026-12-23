"""Tests for the command line interface."""

import pytest
from click.testing import CliRunner

from search_ann_benchmark import runner
from search_ann_benchmark.cli import main
from search_ann_benchmark.engines import ENGINE_REGISTRY


@pytest.mark.parametrize("engine", list(ENGINE_REGISTRY))
def test_version_option_is_applied(engine, monkeypatch):
    """--version must reach the engine config for every engine."""
    versions = []

    def capture(self):
        versions.append(self.engine.engine_config.version)
        raise RuntimeError("stop before starting the engine")

    monkeypatch.setattr(runner.BenchmarkRunner, "setup", capture)
    monkeypatch.setattr(runner.BenchmarkRunner, "cleanup", lambda self: None)

    CliRunner().invoke(main, ["run", engine, "--version", "0.0.0-test"])

    assert versions == ["0.0.0-test"]
