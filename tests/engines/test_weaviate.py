"""Tests for the Weaviate engine."""

import json
from unittest.mock import MagicMock

from search_ann_benchmark.config import DatasetConfig
from search_ann_benchmark.engines.weaviate import WeaviateEngine


def _engine_with_response(config: DatasetConfig, status_code: int, payload: dict) -> tuple[WeaviateEngine, MagicMock]:
    engine = WeaviateEngine(config)
    session = MagicMock()
    session.post.return_value = MagicMock(status_code=status_code, json=lambda: payload, text=json.dumps(payload))
    engine._session = session
    return engine, session


class TestWeaviateSearch:
    """Tests for the REST near-vector search."""

    def test_filtered_search_request_and_response(self, sample_dataset_config: DatasetConfig) -> None:
        payload = {"results": [{"properties": {"doc_id": 7}, "metadata": {"distance": -0.9}}]}
        engine, session = _engine_with_response(sample_dataset_config, 200, payload)

        result = engine.search([0.6, 0.8], top_k=5, filter_query=engine._build_filter_query('a "b" \\ c'))

        url = session.post.call_args.args[0]
        body = json.loads(session.post.call_args.kwargs["data"])
        assert url.endswith("/v1/search/Test_contents/near-vector")
        assert body["vector"] == [0.6, 0.8]
        assert body["limit"] == 5
        assert body["where"] == {"operator": "Equal", "path": ["section"], "valueText": 'a "b" \\ c'}
        assert (result.hits, result.ids, result.scores) == (1, [7], [-0.9])

    def test_unfiltered_search_has_no_where(self, sample_dataset_config: DatasetConfig) -> None:
        engine, session = _engine_with_response(sample_dataset_config, 200, {"results": []})

        engine.search([0.6, 0.8])

        assert "where" not in json.loads(session.post.call_args.kwargs["data"])

    def test_error_response(self, sample_dataset_config: DatasetConfig) -> None:
        engine, _ = _engine_with_response(sample_dataset_config, 422, {"error": [{"message": "boom"}]})

        assert engine.search([0.6, 0.8]).took_ms == -1
