"""Tests for the Milvus engine."""

from unittest.mock import MagicMock

import pytest

from search_ann_benchmark.config import DatasetConfig
from search_ann_benchmark.engines.milvus import MilvusConfig, MilvusEngine


def _compose(tmp_path, dataset_config: DatasetConfig) -> dict:
    yaml = pytest.importorskip("yaml")
    engine = MilvusEngine(dataset_config, MilvusConfig(compose_yaml_path=tmp_path / "compose.yaml"))
    with open(engine.generate_compose_file(), encoding="utf-8") as f:
        return yaml.safe_load(f)["services"]


def test_compose_without_volume_dir(tmp_path, monkeypatch, sample_dataset_config) -> None:
    monkeypatch.delenv("VOLUME_DIR", raising=False)

    services = _compose(tmp_path, sample_dataset_config)

    assert set(services) == {"etcd", "minio", "standalone"}
    assert all("volumes" not in service for service in services.values())
    assert set(services["standalone"]["depends_on"]) == {"etcd", "minio"}


def test_compose_with_volume_dir_chowns_data_before_start(tmp_path, monkeypatch, sample_dataset_config) -> None:
    monkeypatch.setenv("VOLUME_DIR", "/tmp/milvus-data")

    services = _compose(tmp_path, sample_dataset_config)

    assert services["volume-init"]["volumes"] == ["/tmp/milvus-data/volumes/milvus:/var/lib/milvus"]
    assert services["standalone"]["depends_on"]["volume-init"] == {"condition": "service_completed_successfully"}


@pytest.mark.parametrize("top_k,expected_ef", [(10, 100), (100, 100), (200, 200)])
def test_search_applies_target_ef(sample_dataset_config, top_k: int, expected_ef: int) -> None:
    engine = MilvusEngine(sample_dataset_config)
    session = MagicMock()
    session.post.return_value.json.return_value = {"code": 0, "data": [{"id": 1, "distance": 0.5}]}
    engine._session = session

    result = engine.search([0.0] * 768, top_k=top_k)

    assert session.post.call_args.kwargs["json"]["searchParams"]["params"] == {"ef": expected_ef}
    assert result.ids == [1]


@pytest.mark.parametrize(
    "state,pending,complete",
    [("Finished", 0, True), ("Finished", 10, False), ("InProgress", 0, False)],
)
def test_indexing_complete_requires_finished_index(sample_dataset_config, state, pending, complete) -> None:
    engine = MilvusEngine(sample_dataset_config)
    engine._client = MagicMock()
    engine._client.describe_index.return_value = {"state": state, "pending_index_rows": pending}

    assert engine._is_indexing_complete() is complete
