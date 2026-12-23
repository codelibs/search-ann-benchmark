"""Tests for the Elasticsearch index mapping."""

from typing import Any
from unittest.mock import patch

import pytest

from search_ann_benchmark.config import DatasetConfig
from search_ann_benchmark.engines.elasticsearch import ElasticsearchEngine


def _index_options(dataset_config: DatasetConfig) -> dict[str, Any]:
    with patch("search_ann_benchmark.engines.elasticsearch.requests.put") as put:
        put.return_value.status_code = 200
        ElasticsearchEngine(dataset_config).create_index()
    mappings = put.call_args.kwargs["json"]["mappings"]
    return mappings["properties"]["embedding"]["index_options"]


@pytest.mark.parametrize(
    ("quantization", "bits"),
    [("bbq_disk", 1), ("bbq_disk_2bit", 2), ("bbq_disk_4bit", 4)],
)
def test_bbq_disk_keeps_requested_bits(
    sample_dataset_config: DatasetConfig, quantization: str, bits: int
) -> None:
    sample_dataset_config.quantization = quantization

    options = _index_options(sample_dataset_config)

    assert options["bits"] == bits
    # auto_calibrate (default on since 9.6.0) would override bits at merge time
    assert options["auto_calibrate"] is False


def test_unquantized_index_is_explicit_hnsw(sample_dataset_config: DatasetConfig) -> None:
    assert _index_options(sample_dataset_config) == {"type": "hnsw", "m": 32, "ef_construction": 200}
