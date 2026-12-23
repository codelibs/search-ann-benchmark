"""Tests for the Qdrant engine."""

from unittest.mock import MagicMock, patch

import pytest

from search_ann_benchmark.config import DatasetConfig
from search_ann_benchmark.engines.qdrant import QdrantEngine


def _create_schema(config: DatasetConfig) -> dict:
    with patch("search_ann_benchmark.engines.qdrant.requests.put") as put:
        put.return_value = MagicMock(status_code=200)
        QdrantEngine(config).create_index()
    return put.call_args_list[0].kwargs["json"]


class TestQdrantCreateIndex:
    """Tests for the collection schema."""

    def test_unquantized_schema_keeps_ef_construct(self, sample_dataset_config: DatasetConfig) -> None:
        schema = _create_schema(sample_dataset_config)

        assert schema["vectors"]["hnsw_config"] == {"m": 32, "ef_construct": 200, "indexing_algorithm": "hnsw"}
        assert "quantization_config" not in schema

    def test_int8_pins_quantized_vectors(self, sample_dataset_config: DatasetConfig) -> None:
        sample_dataset_config.quantization = "int8"

        scalar = _create_schema(sample_dataset_config)["quantization_config"]["scalar"]

        assert scalar == {"type": "int8", "quantile": 0.99, "memory": "pinned"}


if __name__ == "__main__":
    pytest.main([__file__])
