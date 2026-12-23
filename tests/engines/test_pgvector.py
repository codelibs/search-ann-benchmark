"""Tests for the pgvector engine."""

from unittest.mock import MagicMock

import pytest

from search_ann_benchmark.config import DatasetConfig
from search_ann_benchmark.engines.pgvector import PgvectorConfig, PgvectorEngine


def test_docker_command_tunes_server_for_index_builds(sample_dataset_config: DatasetConfig) -> None:
    cfg = PgvectorConfig(shared_buffers="1GB", maintenance_work_mem="3GB")
    command = PgvectorEngine(sample_dataset_config, cfg).get_docker_command()

    image = command.index(f"pgvector/pgvector:{cfg.version}")
    # docker options go before the image, postgres settings after it
    assert command[command.index("--shm-size") + 1] == "3GB"
    assert command.index("--shm-size") < image
    server_args = command[image + 1 :]
    assert "shared_buffers=1GB" in server_args
    assert "maintenance_work_mem=3GB" in server_args


@pytest.mark.parametrize("quantization", ["none", "halfvec"])
def test_search_sends_one_statement_with_typed_parameter(sample_dataset_config: DatasetConfig, quantization: str) -> None:
    pgvector = pytest.importorskip("pgvector")
    sample_dataset_config.quantization = quantization
    engine = PgvectorEngine(sample_dataset_config)
    engine._conn = MagicMock()
    engine._conn.execute.return_value.fetchall.return_value = [(7, -0.5)]

    result = engine.search([0.5, 0.25], top_k=10, filter_query=engine._build_filter_query("intro"))

    query, params = engine._conn.execute.call_args.args
    expected_type = pgvector.HalfVector if quantization == "halfvec" else pgvector.Vector
    assert engine._conn.execute.call_count == 1
    assert isinstance(params[0], expected_type)
    assert params[1] == "intro"
    assert "WHERE section = %s" in query
    assert ("embedding::halfvec(768) <#> %b" if quantization == "halfvec" else "embedding <#> %b") in query
    assert result.ids == [7]
    assert result.scores == [0.5]


@pytest.mark.parametrize("quantization", ["none", "halfvec"])
def test_insert_uses_binary_copy_matching_column_type(
    sample_dataset_config: DatasetConfig, quantization: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    psycopg = pytest.importorskip("psycopg", exc_type=ImportError)  # needs libpq
    pgvector = pytest.importorskip("pgvector")
    connect = MagicMock()
    monkeypatch.setattr(psycopg, "connect", connect)
    monkeypatch.setattr("pgvector.psycopg.register_vector", MagicMock())
    sample_dataset_config.quantization = quantization

    PgvectorEngine(sample_dataset_config).insert_documents([{"page_id": 0, "rev_id": 2, "section": "a\tb"}], [[0.5, 0.25]], [1])

    cur = connect.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value
    copy = cur.copy.return_value.__enter__.return_value
    assert "FORMAT BINARY" in cur.copy.call_args.args[0]
    vector_type = "halfvec" if quantization == "halfvec" else "vector"
    copy.set_types.assert_called_once_with(["int4", "int4", "int4", "text", vector_type])
    row = copy.write_row.call_args.args[0]
    assert row[:4] == (1, 0, 2, "a\tb")
    assert isinstance(row[4], pgvector.HalfVector if quantization == "halfvec" else pgvector.Vector)
