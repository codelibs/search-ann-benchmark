"""Tests for the OpenSearch index mapping."""

from unittest.mock import patch

from search_ann_benchmark.config import DatasetConfig
from search_ann_benchmark.engines.opensearch import OpenSearchEngine


def test_vector_mapping_uses_derived_source_and_no_quantization(
    sample_dataset_config: DatasetConfig,
) -> None:
    with patch("search_ann_benchmark.engines.opensearch.requests.put") as put:
        put.return_value.status_code = 200
        OpenSearchEngine(sample_dataset_config).create_index()

    mappings = put.call_args.kwargs["json"]["mappings"]
    # excludes would make OpenSearch keep a full copy in _recovery_source
    assert "_source" not in mappings
    vector = mappings["properties"]["embedding"]
    assert vector["data_type"] == "float"
    # mode/compression_level would turn the float32 baseline into quantized search
    assert not {"mode", "compression_level"} & vector.keys()
    assert "encoder" not in vector["method"]["parameters"]
