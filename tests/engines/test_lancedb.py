"""Tests for the LanceDB engine (runs the embedded database)."""

from pathlib import Path

import numpy as np
import pytest

from search_ann_benchmark.config import DatasetConfig
from search_ann_benchmark.engines.lancedb import LancedbConfig, LanceDBEngine

lancedb = pytest.importorskip("lancedb")


def test_results_are_labelled_with_installed_version() -> None:
    engine = LanceDBEngine(DatasetConfig(), LancedbConfig(version="0.0.1"))

    engine.wait_until_ready()

    assert engine.engine_config.version == lancedb.__version__


@pytest.mark.parametrize(
    ("quantization", "index_type"),
    [("none", "IvfHnswFlat"), ("int8", "IvfHnswSq"), ("pq", "IvfPq")],
)
def test_index_is_built_and_searchable(tmp_path: Path, quantization: str, index_type: str) -> None:
    cfg = DatasetConfig(index_size=1000, dimension=32, quantization=quantization)
    engine = LanceDBEngine(cfg, LancedbConfig(db_path=str(tmp_path / "db")))
    vectors = np.random.default_rng(0).standard_normal((1000, 32)).astype(np.float32)
    documents = [{"page_id": i, "rev_id": i, "section": f"s{i % 2}"} for i in range(1000)]

    engine.create_index()
    engine.insert_documents(documents, vectors.tolist(), list(range(1000)))
    engine.wait_for_indexing_complete()

    indices = {i.name: i.index_type for i in engine._get_table().list_indices()}
    assert indices == {"vector_idx": index_type, "section_idx": "BTree"}

    # top_100 with hnsw_ef=100 must not be rejected by the index
    for top_k in (10, 100):
        result = engine.search(vectors[0].tolist(), top_k=top_k, filter_query={"where": "section = 's0'"})
        assert result.hits == top_k
        assert all(doc_id % 2 == 0 for doc_id in result.ids)
