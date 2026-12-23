"""Milvus vector search engine implementation."""

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from search_ann_benchmark.config import DatasetConfig, EngineConfig
from search_ann_benchmark.core.base import VectorSearchEngine, SearchResult
from search_ann_benchmark.core.logging import get_logger

logger = get_logger("engines.milvus")


@dataclass
class MilvusConfig(EngineConfig):
    """Milvus-specific configuration."""

    name: str = "milvus"
    host: str = "localhost"
    port: int = 19540
    version: str = "3.0.8"
    container_name: str = "benchmark_milvus"
    etcd_version: str = "3.5.25"
    minio_version: str = "RELEASE.2024-12-18T13-15-44Z"
    compose_yaml_path: Path = Path("milvus-compose.yaml")


class MilvusEngine(VectorSearchEngine):
    """Milvus vector database implementation."""

    engine_name = "milvus"

    def __init__(self, dataset_config: DatasetConfig, engine_config: MilvusConfig | None = None):
        engine_config = engine_config or MilvusConfig()
        super().__init__(dataset_config, engine_config)
        self._session: requests.Session | None = None
        self._client: Any = None

    def _get_client(self) -> Any:
        """Get or create the pymilvus client."""
        if self._client is None:
            from pymilvus import MilvusClient

            self._client = MilvusClient(uri=self.base_url)
        return self._client

    def _get_session(self) -> requests.Session:
        """Get or create HTTP session for connection pooling."""
        if self._session is None:
            self._session = requests.Session()
            adapter = requests.adapters.HTTPAdapter(pool_connections=10, pool_maxsize=10)
            self._session.mount("http://", adapter)
            self._session.mount("https://", adapter)
        return self._session

    def _close_session(self) -> None:
        """Close HTTP session."""
        if self._session is not None:
            self._session.close()
            self._session = None

    def _close_client(self) -> None:
        """Close the pymilvus client."""
        if self._client is not None:
            self._client.close()
            self._client = None

    @property
    def milvus_config(self) -> MilvusConfig:
        return self.engine_config  # type: ignore

    def get_docker_command(self) -> list[str]:
        # Milvus uses docker-compose, return empty list
        # The actual start is handled by generate_compose_file and run_compose
        return []

    def generate_compose_file(self) -> str:
        """Generate docker-compose.yaml for Milvus."""
        cfg = self.milvus_config
        volume_dir = os.getenv("VOLUME_DIR", "./data")
        use_volume = "#" if os.getenv("VOLUME_DIR") is None else ""

        # The image runs as the unprivileged milvus user, so a bind-mounted
        # (root-owned) data directory has to be chowned before Milvus starts.
        volume_init = ""
        volume_init_dependency = ""
        if not use_volume:
            volume_init = f"""
  volume-init:
    container_name: {cfg.container_name}-volume-init
    image: milvusdb/milvus:v{cfg.version}
    user: "0:0"
    network_mode: none
    entrypoint: ["chown", "-R", "milvus:milvus", "/var/lib/milvus"]
    volumes:
      - {volume_dir}/volumes/milvus:/var/lib/milvus
"""
            volume_init_dependency = """
      volume-init:
        condition: service_completed_successfully"""

        compose_yaml = f"""
services:{volume_init}
  etcd:
    container_name: {cfg.container_name}-etcd
    image: quay.io/coreos/etcd:v{cfg.etcd_version}
    environment:
      - ETCD_AUTO_COMPACTION_MODE=revision
      - ETCD_AUTO_COMPACTION_RETENTION=1000
      - ETCD_QUOTA_BACKEND_BYTES=4294967296
      - ETCD_SNAPSHOT_COUNT=50000
{use_volume}    volumes:
{use_volume}      - {volume_dir}/volumes/etcd:/etcd
    command: etcd -advertise-client-urls=http://etcd:2379 -listen-client-urls http://0.0.0.0:2379 --data-dir /etcd
    healthcheck:
      test: ["CMD", "etcdctl", "endpoint", "health"]
      interval: 30s
      timeout: 20s
      retries: 3

  minio:
    container_name: {cfg.container_name}-minio
    image: milvusdb/minio:{cfg.minio_version}
    environment:
      MINIO_ACCESS_KEY: minioadmin
      MINIO_SECRET_KEY: minioadmin
{use_volume}    volumes:
{use_volume}      - {volume_dir}/volumes/minio:/minio_data
    command: minio server /minio_data --console-address ":9001"
    healthcheck:
      test: ["CMD", "mc", "ready", "local"]
      interval: 30s
      timeout: 20s
      retries: 3

  standalone:
    container_name: {cfg.container_name}-standalone
    image: milvusdb/milvus:v{cfg.version}
    command: ["milvus", "run", "standalone"]
    security_opt:
    - seccomp:unconfined
    environment:
      MINIO_REGION: us-east-1
      ETCD_ENDPOINTS: etcd:2379
      MINIO_ADDRESS: minio:9000
{use_volume}    volumes:
{use_volume}      - {volume_dir}/volumes/milvus:/var/lib/milvus
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9091/healthz"]
      interval: 30s
      start_period: 90s
      timeout: 20s
      retries: 3
    ports:
      - "{cfg.port}:19530"
      - "9091:9091"
    depends_on:{volume_init_dependency}
      etcd:
        condition: service_started
      minio:
        condition: service_started

networks:
  default:
    name: {cfg.container_name}
"""
        with open(cfg.compose_yaml_path, "w", encoding="utf-8") as f:
            f.write(compose_yaml)

        return str(cfg.compose_yaml_path)

    def wait_until_ready(self, timeout: int = 120) -> bool:
        logger.info(f"Waiting for {self.engine_config.container_name}...")
        start = time.perf_counter()
        for attempt in range(timeout):
            elapsed = time.perf_counter() - start
            try:
                logger.debug(f"Health check attempt {attempt+1}/{timeout}, elapsed={elapsed:.1f}s")
                response = requests.post(
                    f"{self.base_url}/v2/vectordb/collections/create",
                    headers={"Accept": "application/json", "Content-Type": "application/json"},
                    json={"collectionName": "healthcheck", "dimension": 256},
                    timeout=5,
                )
                obj = response.json()
                logger.debug(f"Health check response: status={response.status_code}, code={obj.get('code')}")
                if response.status_code == 200 and obj.get("code") == 0:
                    logger.info(f"Engine ready after {elapsed:.1f}s [OK]")
                    # Clean up healthcheck collection
                    requests.post(
                        f"{self.base_url}/v2/vectordb/collections/drop",
                        headers={"Accept": "application/json", "Content-Type": "application/json"},
                        json={"collectionName": "healthcheck"},
                    )
                    return True
            except requests.exceptions.RequestException as e:
                logger.debug(f"Health check failed: {type(e).__name__}: {e}")
            if not logger.isEnabledFor(logging.DEBUG):
                print(".", end="", flush=True)
            time.sleep(1)
        if not logger.isEnabledFor(logging.DEBUG):
            print("")
        logger.error(f"Engine not ready after {timeout}s [FAIL]")
        return False

    def create_index(self) -> None:
        from pymilvus import MilvusClient, DataType

        cfg = self.dataset_config
        print(f"Creating Collection {cfg.index_name}... ", end="")

        client = self._get_client()

        schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
        schema.add_field(field_name="embedding", datatype=DataType.FLOAT_VECTOR, dim=cfg.dimension)
        schema.add_field(field_name="page_id", datatype=DataType.INT64)
        schema.add_field(field_name="rev_id", datatype=DataType.INT64)
        schema.add_field(field_name="section", datatype=DataType.VARCHAR, max_length=200)

        index_params = client.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            index_type="HNSW",
            metric_type=self.normalize_distance(cfg.distance),
            params={
                "M": cfg.hnsw_m,
                "efConstruction": cfg.hnsw_ef_construction,
            },
        )

        client.create_collection(
            collection_name=cfg.index_name,
            schema=schema,
            index_params=index_params,
        )

        response = client.get_load_state(collection_name=cfg.index_name)
        if response.get("state") == 3:  # Loaded
            print("[OK]")
        else:
            print(f"[FAIL] {response}")

    def wait_for_indexing_complete(self, check_interval: float = 1.0, stable_count: int = 30) -> None:
        """Flush, then wait until the HNSW index covers every row."""
        # Unflushed rows stay in growing segments, which are searched without the HNSW index
        self._get_client().flush(collection_name=self.dataset_config.index_name)
        super().wait_for_indexing_complete(check_interval, stable_count)

    def _is_indexing_complete(self) -> bool:
        info = self._get_client().describe_index(
            collection_name=self.dataset_config.index_name,
            index_name="embedding",
        )
        return bool(info.get("state") == "Finished" and info.get("pending_index_rows") == 0)

    def delete_index(self) -> None:
        cfg = self.dataset_config
        print(f"Deleting Collection {cfg.index_name}... ", end="")
        response = requests.post(
            f"{self.base_url}/v2/vectordb/collections/drop",
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            json={"collectionName": cfg.index_name},
            timeout=10,
        )
        ok = response.status_code == 200 and response.json().get("code") == 0
        print("[OK]" if ok else f"[FAIL]\n{response.text}")
        self._close_session()
        self._close_client()

    def get_index_info(self) -> dict[str, Any]:
        cfg = self.dataset_config
        response = requests.post(
            f"{self.base_url}/v2/vectordb/entities/query",
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            json={
                "collectionName": cfg.index_name,
                "outputFields": ["count(*)"],
                "filter": "id > 0",
            },
        )
        obj = response.json()
        count = obj.get("data", [{}])[0].get("count(*)", 0) if obj.get("code") == 0 else 0
        return {"num_of_docs": count}

    def insert_documents(
        self,
        documents: list[dict[str, Any]],
        embeddings: list[list[float]],
        ids: list[int],
    ) -> float:
        cfg = self.dataset_config
        logger.debug(f"Preparing insert request: {len(ids)} docs")

        # Build document list for batch insert
        docs = [
            {"id": doc_id, "embedding": embedding, **doc}
            for doc, embedding, doc_id in zip(documents, embeddings, ids)
        ]

        start_time = time.perf_counter()
        response = requests.post(
            f"{self.base_url}/v2/vectordb/entities/insert",
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            json={"collectionName": cfg.index_name, "data": docs},
        )
        elapsed = time.perf_counter() - start_time

        result = response.json()
        if result.get("code") == 0:
            insert_count = result.get("data", {}).get("insertCount", len(ids))
            logger.debug(f"Insert completed: {insert_count} docs in {elapsed:.3f}s [OK]")
            return elapsed
        else:
            logger.error(f"Insert failed: code={result.get('code')} message={result.get('message')}")
            return 0

    def search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        filter_query: dict[str, Any] | None = None,
    ) -> SearchResult:
        cfg = self.dataset_config

        query: dict[str, Any] = {
            "collectionName": cfg.index_name,
            "annsField": "embedding",
            "data": [query_vector],
            "limit": top_k,
            "searchParams": {
                "metricType": self.normalize_distance(cfg.distance),
                # Without an explicit ef Milvus searches HNSW with ef=max(top_k, 16); ef must be >= top_k
                "params": {"ef": max(cfg.hnsw_ef, top_k)},
            },
        }

        if filter_query:
            query["filter"] = filter_query

        start_time = time.perf_counter()
        response = self._get_session().post(
            f"{self.base_url}/v2/vectordb/entities/search",
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            json=query,
            timeout=10,
        )
        took_ms = (time.perf_counter() - start_time) * 1000

        obj = response.json()
        if obj.get("code") == 0:
            results = obj.get("data", [])
            return SearchResult(
                query_id=0,
                took_ms=took_ms,
                hits=len(results),
                ids=[x.get("id") for x in results],
                scores=[x.get("distance") for x in results],
            )

        print(f"[FAIL][{response.status_code}] {response.text}")
        return SearchResult(query_id=0, took_ms=-1, hits=-1, ids=[], scores=[])

    def _build_filter_query(self, section: str) -> dict[str, Any]:
        # Escape quotes to prevent expression injection
        escaped_section = section.replace("\\", "\\\\").replace('"', '\\"')
        # Milvus uses string filter expressions
        return f'section == "{escaped_section}"'  # type: ignore

    def normalize_distance(self, distance: str) -> str:
        mapping = {
            "dot_product": "IP",
            "cosine": "COSINE",
        }
        return mapping.get(distance, distance)
