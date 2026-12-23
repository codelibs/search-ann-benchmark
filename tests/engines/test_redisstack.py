"""Tests for the Redis (Query Engine) engine."""

from typing import Any

from search_ann_benchmark.config import DatasetConfig
from search_ann_benchmark.engines.redisstack import RedisStackConfig, RedisStackEngine


class FakeClient:
    """Answers with the RESP2 reply shapes of Redis 8."""

    def __init__(self, buffered: int = 0) -> None:
        self.buffered = buffered
        self.commands: list[tuple[Any, ...]] = []

    def execute_command(self, *args: Any) -> list[Any]:
        self.commands.append(args)
        if args[0] == "FT.INFO":
            return [b"num_docs", 10, b"indexing", 0]
        return [2, b"doc:7", [b"__embedding_score", b"0.25"], b"doc:3", [b"__embedding_score", b"0.5"]]

    def info(self, section: str) -> dict[str, Any]:
        return {"search_tiered_index_frontend_buffer_size": self.buffered}


def make_engine(client: FakeClient) -> RedisStackEngine:
    engine = RedisStackEngine(DatasetConfig(), RedisStackConfig())
    engine._client = client
    return engine


def test_indexing_waits_for_background_hnsw_insertion() -> None:
    assert not make_engine(FakeClient(buffered=5))._is_indexing_complete()
    assert make_engine(FakeClient(buffered=0))._is_indexing_complete()


def test_search_returns_only_the_score_field() -> None:
    client = FakeClient()

    result = make_engine(client).search([0.0] * 768, top_k=10)

    assert result.ids == [7, 3]
    assert result.scores == [0.25, 0.5]
    command = client.commands[0]
    assert command[command.index("RETURN") + 1 : command.index("RETURN") + 3] == ("1", "__embedding_score")
