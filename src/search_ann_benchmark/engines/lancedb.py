"""LanceDB vector search engine implementation."""

import logging
import shutil
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal, cast

import pyarrow as pa

from search_ann_benchmark.config import DatasetConfig, EngineConfig
from search_ann_benchmark.core.base import VectorSearchEngine, SearchResult
from search_ann_benchmark.core.logging import get_logger

logger = get_logger("engines.lancedb")


@dataclass
class LancedbConfig(EngineConfig):
    """LanceDB-specific configuration."""

    name: str = "lancedb"
    host: str = "localhost"
    port: int = 0  # Not used for embedded database
    version: str = "0.42.1"
    container_name: str = ""  # Not used for embedded database
    db_path: str = ".lancedb"


class LanceDBEngine(VectorSearchEngine):
    """LanceDB embedded vector database implementation.

    LanceDB is an embedded vector database similar to SQLite.
    It doesn't require a separate server process.
    """

    engine_name = "lancedb"

    def __init__(self, dataset_config: DatasetConfig, engine_config: LancedbConfig | None = None):
        engine_config = engine_config or LancedbConfig()
        super().__init__(dataset_config, engine_config)
        self._db = None
        self._table = None

    @property
    def engine_config(self) -> LancedbConfig:
        return self._engine_config

    @engine_config.setter
    def engine_config(self, value: LancedbConfig) -> None:
        self._engine_config = value

    def _get_db(self) -> Any:
        """Get or create LanceDB database connection."""
        import lancedb

        if self._db is None:
            self._db = lancedb.connect(self.engine_config.db_path)
        return self._db

    def _get_table(self) -> Any:
        """Get the table reference."""
        if self._table is None:
            self._table = self._get_db().open_table(self.dataset_config.index_name)
        return self._table

    def get_docker_command(self) -> list[str]:
        """LanceDB is embedded, no Docker required."""
        return []

    def wait_until_ready(self, timeout: int = 60) -> bool:
        """LanceDB is always ready as an embedded database."""
        import lancedb

        # The version is only a label here: record what is installed, not what was requested
        if self.engine_config.version != lancedb.__version__:
            logger.warning(
                f"LanceDB {self.engine_config.version} requested, but {lancedb.__version__} is installed; "
                f"labelling results as {lancedb.__version__}"
            )
            self.engine_config.version = lancedb.__version__
        logger.info("LanceDB is an embedded database, no startup required [OK]")
        return True

    def create_index(self) -> None:
        """Create the LanceDB table with appropriate schema."""
        cfg = self.dataset_config
        print(f"Creating {cfg.index_name}... ", end="")

        try:
            db = self._get_db()

            # Define schema with PyArrow
            schema = pa.schema([
                pa.field("id", pa.int64()),
                pa.field("vector", pa.list_(pa.float32(), cfg.dimension)),
                pa.field("page_id", pa.int64()),
                pa.field("rev_id", pa.int64()),
                pa.field("section", pa.utf8()),
            ])

            # Create empty table with schema
            self._table = db.create_table(cfg.index_name, schema=schema)
            print(f"[OK] -> {self._table}")

        except Exception as e:
            print(f"[FAIL] {e}")
            raise

    def _create_vector_index(self) -> None:
        """Create vector index after data insertion for better performance."""
        from lancedb.index import HnswFlat, HnswSq, IvfPq

        cfg = self.dataset_config
        metric = cast(Literal["l2", "cosine", "dot"], self.normalize_distance(cfg.distance))

        index_config: HnswFlat | HnswSq | IvfPq
        if cfg.quantization == "pq":
            index_config = IvfPq(distance_type=metric, num_partitions=max(1, cfg.index_size // 8192))
        else:
            # HNSW indexes benefit from few IVF partitions; more partitions fragment
            # the HNSW graphs and hurt quality.
            index_class = HnswSq if cfg.quantization in ("sq", "int8") else HnswFlat
            index_config = index_class(
                distance_type=metric,
                num_partitions=max(1, cfg.index_size // 500000),
                m=cfg.hnsw_m,
                ef_construction=cfg.hnsw_ef_construction,
            )

        logger.info(f"Creating vector index: {index_config}")
        # A failure must abort the run: without an index, search is silently brute force
        self._get_table().create_index("vector", config=index_config)
        logger.info("Vector index created [OK]")

    def delete_index(self) -> None:
        """Delete the LanceDB table."""
        cfg = self.dataset_config
        print(f"Deleting {cfg.index_name}... ", end="")

        try:
            db = self._get_db()
            db.drop_table(cfg.index_name)
            self._table = None
            print("[OK]")
        except Exception as e:
            print(f"[FAIL] {e}")

        # Optionally clean up the database directory
        try:
            db_path = Path(self.engine_config.db_path)
            if db_path.exists():
                shutil.rmtree(db_path)
                logger.debug(f"Cleaned up database directory: {db_path}")
        except Exception as e:
            logger.debug(f"Failed to clean up database directory: {e}")

    def get_index_info(self) -> dict[str, Any]:
        """Get information about the current table."""
        try:
            table = self._get_table()
            return {"num_of_docs": table.count_rows()}
        except Exception as e:
            print(f"[FAIL] {e}")
        return {}

    def insert_documents(
        self,
        documents: list[dict[str, Any]],
        embeddings: list[list[float]],
        ids: list[int],
    ) -> float:
        """Insert documents with embeddings into the table."""
        logger.debug(f"Preparing insert request: {len(ids)} docs")

        # Prepare data as list of dictionaries
        data = []
        for i, (doc, embedding, doc_id) in enumerate(zip(documents, embeddings, ids)):
            data.append({
                "id": doc_id,
                "vector": embedding,
                "page_id": doc.get("page_id", 0),
                "rev_id": doc.get("rev_id", 0),
                "section": doc.get("section", ""),
            })

        start_time = time.perf_counter()
        try:
            self._get_table().add(data)
            elapsed = time.perf_counter() - start_time
            logger.debug(f"Insert completed: {len(ids)} docs in {elapsed:.3f}s [OK]")
            print(f"[OK] {elapsed:.3f}s")
            return elapsed
        except Exception as e:
            logger.error(f"Insert failed: {e}")
            print(f"[FAIL] {e}")
            return 0

    def wait_for_indexing_complete(self, check_interval: float = 1.0, stable_count: int = 3) -> None:
        """Create vector index after all data is inserted.

        LanceDB builds indexes after data insertion for optimal performance.
        """
        from lancedb.index import BTree

        table = self._get_table()

        # Compact the small fragments left behind by batched inserts, and drop the
        # superseded files right away (kept for 7 days by default) to save disk
        logger.info("Compacting table...")
        table.optimize(cleanup_older_than=timedelta(0))

        logger.info("Building vector index...")
        start = time.perf_counter()
        self._create_vector_index()
        elapsed = time.perf_counter() - start
        logger.info(f"Vector index built in {elapsed:.1f}s")

        # Create scalar index for filtering
        table.create_index("section", config=BTree())
        logger.info("Scalar index on 'section' created [OK]")

    def search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        filter_query: dict[str, Any] | None = None,
    ) -> SearchResult:
        """Execute a vector search query."""
        cfg = self.dataset_config

        start_time = time.perf_counter()
        try:
            # Build query
            query = self._get_table().search(query_vector)

            # Set distance metric
            query = query.distance_type(self.normalize_distance(cfg.distance))

            # Apply filter if provided
            # Prefiltering returns top_k matching rows, so no fetch multiplier is needed
            if filter_query:
                where_clause = filter_query.get("where", "")
                if where_clause:
                    query = query.where(where_clause, prefilter=True)

            # Set search parameters
            query = query.ef(cfg.hnsw_ef)
            nprobes = max(1, min(50, cfg.hnsw_ef // 2))
            query = query.nprobes(nprobes)
            # Re-rank quantized candidates with the raw vectors. HNSW rejects
            # ef < top_k * refine_factor, so SQ cannot re-rank large pages.
            if cfg.quantization == "pq" or (
                cfg.quantization in ("sq", "int8") and 2 * top_k <= cfg.hnsw_ef
            ):
                query = query.refine_factor(2)

            # Return ids only, like the other engines; by default every column,
            # including the raw vector, is materialized
            results = query.select(["id", "_distance"]).limit(top_k).to_list()
            took_ms = (time.perf_counter() - start_time) * 1000

            # Extract results
            ids_list = [int(r.get("id", 0)) for r in results]
            # LanceDB returns _distance field (lower is better for most metrics)
            distances = [float(r.get("_distance", 0)) for r in results]

            # Convert distances to scores (similarity)
            # For L2/Euclidean: score = 1 / (1 + distance)
            # For cosine: score = 1 - distance (cosine distance ranges 0-2)
            # For dot product: score = -distance (negated distance)
            distance_type = cfg.distance
            if distance_type in ("cosine", "Cosine"):
                scores = [1 - d for d in distances]
            elif distance_type in ("dot_product", "Dot", "dot", "ip", "IP"):
                scores = [-d for d in distances]
            else:  # L2/Euclidean
                scores = [1 / (1 + d) for d in distances]

            return SearchResult(
                query_id=0,
                took_ms=took_ms,
                hits=len(ids_list),
                ids=ids_list,
                scores=scores,
            )

        except Exception as e:
            print(f"[FAIL] {e}")
            return SearchResult(query_id=0, took_ms=-1, hits=-1, ids=[], scores=[])

    def _build_filter_query(self, section: str) -> dict[str, Any]:
        """Build a filter query for the given section.

        LanceDB uses SQL-like WHERE clauses for filtering.
        """
        # Escape single quotes in the section string
        escaped_section = section.replace("'", "''")
        return {"where": f"section = '{escaped_section}'"}

    def normalize_distance(self, distance: str) -> str:
        """Convert distance metric name to LanceDB format.

        LanceDB supports: L2, cosine, dot
        """
        mapping = {
            "dot_product": "dot",
            "Dot": "dot",
            "IP": "dot",
            "ip": "dot",
            "cosine": "cosine",
            "Cosine": "cosine",
            "euclidean": "L2",
            "l2": "L2",
            "L2": "L2",
        }
        return mapping.get(distance, "L2")
