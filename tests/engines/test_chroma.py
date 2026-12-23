"""Tests for the Chroma engine."""

from unittest.mock import MagicMock

from search_ann_benchmark.config import DatasetConfig
from search_ann_benchmark.engines.chroma import ChromaEngine


def test_create_index_passes_hnsw_configuration(sample_dataset_config: DatasetConfig) -> None:
    """HNSW parameters must reach the server, which otherwise silently uses its defaults."""
    engine = ChromaEngine(sample_dataset_config)
    engine._client = MagicMock()

    engine.create_index()

    engine._client.create_collection.assert_called_once_with(
        name="test_contents",
        configuration={"hnsw": {"space": "ip", "ef_construction": 200, "ef_search": 100, "max_neighbors": 32}},
    )


def test_search_converts_distances_without_fetching_metadata(sample_dataset_config: DatasetConfig) -> None:
    engine = ChromaEngine(sample_dataset_config)
    engine._collection = MagicMock()
    engine._collection.query.return_value = {"ids": [["2", "1"]], "distances": [[0.25, 0.5]]}
    where = engine._build_filter_query("intro")

    result = engine.search([0.1, 0.2], top_k=2, filter_query=where)

    engine._collection.query.assert_called_once_with(
        query_embeddings=[0.1, 0.2], n_results=2, include=["distances"], where=where
    )
    assert result.ids == [2, 1]
    assert result.scores == [0.75, 0.5]
