"""Tests for the ClickHouse engine."""

from unittest.mock import patch

import pytest

from search_ann_benchmark.config import DatasetConfig
from search_ann_benchmark.engines.clickhouse import ClickHouseEngine


@pytest.mark.parametrize(
    ("quantization", "index_quantization"),
    [("none", "f32"), ("int8", "i8")],
)
def test_create_index_quantization(quantization: str, index_quantization: str) -> None:
    """The HNSW graph is quantized only when a quantization variant asks for it."""
    engine = ClickHouseEngine(DatasetConfig(quantization=quantization))

    with patch.object(engine, "_execute_query") as execute_query:
        engine.create_index()

    sql = execute_query.call_args.args[0]
    assert f"768, '{index_quantization}', 32, 200)" in sql
    assert "embedding Array(Float32) CODEC(NONE)" in sql


def test_search_sends_reference_vector_as_float32_bytes() -> None:
    engine = ClickHouseEngine(DatasetConfig())

    with patch.object(engine, "_execute_query", return_value={"data": []}) as execute_query:
        engine.search([1.0, -2.0], top_k=10)

    sql = execute_query.call_args.args[0]
    # little-endian float32: 1.0 -> 0000803f, -2.0 -> 000000c0
    assert "cosineDistance(embedding, reinterpret(unhex('0000803f000000c0'), 'Array(Float32)'))" in sql
