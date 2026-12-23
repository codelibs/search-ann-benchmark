"""Engine versions must agree between the code, the CI workflows and the README."""

import re
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest

from search_ann_benchmark.config import DatasetConfig
from search_ann_benchmark.engines import ENGINE_REGISTRY

ROOT = Path(__file__).parent.parent

README_LABELS = {
    "qdrant": "Qdrant",
    "elasticsearch": "Elasticsearch",
    "opensearch": "OpenSearch",
    "milvus": "Milvus",
    "weaviate": "Weaviate",
    "vespa": "Vespa",
    "pgvector": "pgvector",
    "chroma": "Chroma",
    "clickhouse": "ClickHouse",
    "lancedb": "LanceDB",
    "redisstack": "Redis",
    "vald": "Vald",
}


def config_version(engine: str) -> str:
    return ENGINE_REGISTRY[engine](DatasetConfig()).engine_config.version


@pytest.mark.parametrize("engine", list(ENGINE_REGISTRY))
def test_workflows_use_config_version(engine):
    """Workflows pass ENGINE_VERSION as --version, which overrides the config."""
    workflows = sorted((ROOT / ".github/workflows").glob(f"run-{engine}*-linux.yml"))
    assert workflows

    for workflow in workflows:
        found = re.findall(r'^\s*ENGINE_VERSION: "([^"]+)"', workflow.read_text(), flags=re.M)
        assert found == [config_version(engine)], workflow.name


@pytest.mark.parametrize("engine", list(ENGINE_REGISTRY))
def test_readme_lists_config_version(engine):
    readme = (ROOT / "README.md").read_text()
    row = re.search(rf"^\| {README_LABELS[engine]} \| ([^|]+) \|", readme, flags=re.M)

    assert row and row.group(1) == config_version(engine)


def test_lancedb_version_matches_installed_library():
    """LanceDB is embedded: the locked library is what gets measured."""
    try:
        installed = version("lancedb")
    except PackageNotFoundError:
        pytest.skip("lancedb extra is not installed")

    assert installed == config_version("lancedb")
