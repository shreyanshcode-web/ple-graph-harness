"""SQLite WAL L2 durable encrypted cache and knowledge-graph persistence store."""

from __future__ import annotations

from contextlib import closing
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..security.crypto import CryptoEnvelope


class SQLiteL2Store:
    """Thread-safe SQLite WAL store with AEAD-encrypted value envelopes."""

    def __init__(self, db_path: Path, crypto: CryptoEnvelope) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.crypto = crypto
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            with closing(self._connect()) as conn, conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS l2_cache (
                        cache_key TEXT PRIMARY KEY,
                        namespace TEXT NOT NULL,
                        expires_at REAL,
                        updated_at REAL NOT NULL,
                        encrypted_value TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_l2_ns ON l2_cache(namespace);

                    CREATE TABLE IF NOT EXISTS graph_metadata (
                        graph_id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        encrypted_ontology TEXT
                    );

                    CREATE TABLE IF NOT EXISTS graph_nodes (
                        graph_id TEXT NOT NULL,
                        uuid TEXT NOT NULL,
                        name TEXT NOT NULL,
                        entity_type TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        encrypted_body TEXT NOT NULL,
                        PRIMARY KEY (graph_id, uuid)
                    );
                    CREATE INDEX IF NOT EXISTS idx_gnodes_name ON graph_nodes(graph_id, name);

                    CREATE TABLE IF NOT EXISTS graph_edges (
                        graph_id TEXT NOT NULL,
                        uuid TEXT NOT NULL,
                        name TEXT NOT NULL,
                        source_uuid TEXT NOT NULL,
                        target_uuid TEXT NOT NULL,
                        valid_at TEXT,
                        invalid_at TEXT,
                        expired_at TEXT,
                        created_at TEXT NOT NULL,
                        encrypted_body TEXT NOT NULL,
                        PRIMARY KEY (graph_id, uuid)
                    );
                    CREATE INDEX IF NOT EXISTS idx_gedges_src ON graph_edges(graph_id, source_uuid);
                    CREATE INDEX IF NOT EXISTS idx_gedges_tgt ON graph_edges(graph_id, target_uuid);

                    CREATE TABLE IF NOT EXISTS graph_episodes (
                        graph_id TEXT NOT NULL,
                        episode_id TEXT NOT NULL,
                        source_ref TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        encrypted_body TEXT NOT NULL,
                        PRIMARY KEY (graph_id, episode_id)
                    );

                    CREATE TABLE IF NOT EXISTS vector_entries (
                        vector_id TEXT PRIMARY KEY,
                        model_api TEXT NOT NULL,
                        namespace TEXT NOT NULL,
                        discipline TEXT NOT NULL,
                        source_ref TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        dim INTEGER NOT NULL,
                        vector_blob BLOB NOT NULL,
                        created_at TEXT NOT NULL,
                        encrypted_payload TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_vec_model_ns ON vector_entries(model_api, namespace);
                    CREATE INDEX IF NOT EXISTS idx_vec_disc ON vector_entries(discipline);
                    CREATE INDEX IF NOT EXISTS idx_vec_hash ON vector_entries(model_api, namespace, content_hash);
                    """
                )

    def cache_get(self, cache_key: str, namespace: str) -> Optional[Any]:
        now = time.time()
        with self._lock:
            with closing(self._connect()) as conn, conn:
                row = conn.execute(
                    "SELECT expires_at, encrypted_value FROM l2_cache WHERE cache_key = ? AND namespace = ?",
                    (cache_key, namespace),
                ).fetchone()
                if not row:
                    return None
                expires_at, enc = row
                if expires_at is not None and now > expires_at:
                    conn.execute("DELETE FROM l2_cache WHERE cache_key = ?", (cache_key,))
                    return None
        try:
            return self.crypto.decrypt_json(
                enc, expected_purpose="cache", expected_context=namespace
            )
        except Exception:
            return None

    def cache_set(
        self,
        cache_key: str,
        namespace: str,
        value: Any,
        *,
        ttl_sec: int = 3600,
    ) -> None:
        now = time.time()
        expires_at = (now + ttl_sec) if ttl_sec > 0 else None
        enc = self.crypto.encrypt_json(value, purpose="cache", context=namespace)
        with self._lock:
            with closing(self._connect()) as conn, conn:
                conn.execute(
                    """
                    INSERT INTO l2_cache (cache_key, namespace, expires_at, updated_at, encrypted_value)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        namespace = excluded.namespace,
                        expires_at = excluded.expires_at,
                        updated_at = excluded.updated_at,
                        encrypted_value = excluded.encrypted_value
                    """,
                    (cache_key, namespace, expires_at, now, enc),
                )

    def cache_delete(self, cache_key: str) -> None:
        with self._lock:
            with closing(self._connect()) as conn, conn:
                conn.execute("DELETE FROM l2_cache WHERE cache_key = ?", (cache_key,))

    def cache_invalidate_namespace(self, namespace: str) -> int:
        with self._lock:
            with closing(self._connect()) as conn, conn:
                cur = conn.execute("DELETE FROM l2_cache WHERE namespace = ?", (namespace,))
                return cur.rowcount

    # --- Graph persistence methods (encrypted payloads with queryable temporal columns) ---

    def save_graph_meta(self, graph_id: str, name: str, created_at: str, ontology: Dict[str, Any]) -> None:
        enc = self.crypto.encrypt_json(ontology, purpose="sqlite", context=graph_id)
        with self._lock:
            with closing(self._connect()) as conn, conn:
                conn.execute(
                    """
                    INSERT INTO graph_metadata (graph_id, name, created_at, encrypted_ontology)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(graph_id) DO UPDATE SET
                        name = excluded.name,
                        encrypted_ontology = excluded.encrypted_ontology
                    """,
                    (graph_id, name, created_at, enc),
                )

    def save_node(
        self,
        graph_id: str,
        uuid: str,
        name: str,
        entity_type: str,
        created_at: str,
        body: Dict[str, Any],
    ) -> None:
        enc = self.crypto.encrypt_json(body, purpose="sqlite", context=graph_id)
        with self._lock:
            with closing(self._connect()) as conn, conn:
                conn.execute(
                    """
                    INSERT INTO graph_nodes (graph_id, uuid, name, entity_type, created_at, encrypted_body)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(graph_id, uuid) DO UPDATE SET
                        name = excluded.name,
                        entity_type = excluded.entity_type,
                        encrypted_body = excluded.encrypted_body
                    """,
                    (graph_id, uuid, name, entity_type, created_at, enc),
                )

    def save_edge(
        self,
        graph_id: str,
        uuid: str,
        name: str,
        source_uuid: str,
        target_uuid: str,
        valid_at: Optional[str],
        invalid_at: Optional[str],
        expired_at: Optional[str],
        created_at: str,
        body: Dict[str, Any],
    ) -> None:
        enc = self.crypto.encrypt_json(body, purpose="sqlite", context=graph_id)
        with self._lock:
            with closing(self._connect()) as conn, conn:
                conn.execute(
                    """
                    INSERT INTO graph_edges (
                        graph_id, uuid, name, source_uuid, target_uuid,
                        valid_at, invalid_at, expired_at, created_at, encrypted_body
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(graph_id, uuid) DO UPDATE SET
                        valid_at = excluded.valid_at,
                        invalid_at = excluded.invalid_at,
                        expired_at = excluded.expired_at,
                        encrypted_body = excluded.encrypted_body
                    """,
                    (
                        graph_id,
                        uuid,
                        name,
                        source_uuid,
                        target_uuid,
                        valid_at,
                        invalid_at,
                        expired_at,
                        created_at,
                        enc,
                    ),
                )

    def save_episode(
        self,
        graph_id: str,
        episode_id: str,
        source_ref: str,
        content_hash: str,
        created_at: str,
        body: Dict[str, Any],
    ) -> None:
        enc = self.crypto.encrypt_json(body, purpose="sqlite", context=graph_id)
        with self._lock:
            with closing(self._connect()) as conn, conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO graph_episodes (
                        graph_id, episode_id, source_ref, content_hash, created_at, encrypted_body
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (graph_id, episode_id, source_ref, content_hash, created_at, enc),
                )

    def load_graph_nodes(self, graph_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            with closing(self._connect()) as conn, conn:
                rows = conn.execute(
                    "SELECT encrypted_body FROM graph_nodes WHERE graph_id = ?",
                    (graph_id,),
                ).fetchall()
        return [
            self.crypto.decrypt_json(r[0], expected_purpose="sqlite", expected_context=graph_id)
            for r in rows
        ]

    def load_graph_edges(self, graph_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            with closing(self._connect()) as conn, conn:
                rows = conn.execute(
                    "SELECT encrypted_body FROM graph_edges WHERE graph_id = ?",
                    (graph_id,),
                ).fetchall()
        return [
            self.crypto.decrypt_json(r[0], expected_purpose="sqlite", expected_context=graph_id)
            for r in rows
        ]

    def episode_exists_by_hash(self, graph_id: str, content_hash: str) -> bool:
        with self._lock:
            with closing(self._connect()) as conn, conn:
                row = conn.execute(
                    "SELECT 1 FROM graph_episodes WHERE graph_id = ? AND content_hash = ? LIMIT 1",
                    (graph_id, content_hash),
                ).fetchone()
        return row is not None

    # --- AEAD Encrypted Persistent Vector Database Storage ---

    def vector_upsert(
        self,
        *,
        vector_id: str,
        model_api: str,
        namespace: str,
        discipline: str,
        source_ref: str,
        content_hash: str,
        dim: int,
        vector_bytes: bytes,
        created_at: str,
        payload: Dict[str, Any],
    ) -> None:
        enc = self.crypto.encrypt_json(payload, purpose="vector", context=f"{model_api}:{namespace}")
        with self._lock:
            with closing(self._connect()) as conn, conn:
                conn.execute(
                    """
                    INSERT INTO vector_entries (
                        vector_id, model_api, namespace, discipline, source_ref,
                        content_hash, dim, vector_blob, created_at, encrypted_payload
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(vector_id) DO UPDATE SET
                        model_api = excluded.model_api,
                        namespace = excluded.namespace,
                        discipline = excluded.discipline,
                        source_ref = excluded.source_ref,
                        content_hash = excluded.content_hash,
                        dim = excluded.dim,
                        vector_blob = excluded.vector_blob,
                        encrypted_payload = excluded.encrypted_payload
                    """,
                    (
                        vector_id,
                        model_api,
                        namespace,
                        discipline,
                        source_ref,
                        content_hash,
                        dim,
                        vector_bytes,
                        created_at,
                        enc,
                    ),
                )

    def vector_find_by_hash(self, model_api: str, namespace: str, content_hash: str) -> Optional[str]:
        with self._lock:
            with closing(self._connect()) as conn, conn:
                row = conn.execute(
                    "SELECT vector_id FROM vector_entries WHERE model_api = ? AND namespace = ? AND content_hash = ? LIMIT 1",
                    (model_api, namespace, content_hash),
                ).fetchone()
        return str(row[0]) if row else None

    def vector_fetch_candidates(
        self,
        *,
        model_api: Optional[str] = None,
        namespace: Optional[str] = None,
        discipline: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if model_api:
            clauses.append("model_api = ?")
            params.append(model_api)
        if namespace:
            clauses.append("namespace = ?")
            params.append(namespace)
        if discipline:
            clauses.append("discipline = ?")
            params.append(discipline)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT vector_id, model_api, namespace, discipline, source_ref, dim, vector_blob, created_at, encrypted_payload "
            f"FROM vector_entries {where}"
        )
        with self._lock:
            with closing(self._connect()) as conn, conn:
                rows = conn.execute(sql, params).fetchall()
        out: List[Dict[str, Any]] = []
        for vid, m_api, ns, disc, src, dim, blob, ts, enc in rows:
            try:
                dec = self.crypto.decrypt_json(enc, expected_purpose="vector", expected_context=f"{m_api}:{ns}")
            except Exception:
                continue
            out.append(
                {
                    "vector_id": vid,
                    "model_api": m_api,
                    "namespace": ns,
                    "discipline": disc,
                    "source_ref": src,
                    "dim": int(dim),
                    "vector_blob": blob,
                    "created_at": ts,
                    "payload": dec,
                }
            )
        return out

    def vector_stats_by_model(self) -> Dict[str, Any]:
        with self._lock:
            with closing(self._connect()) as conn, conn:
                rows = conn.execute(
                    "SELECT model_api, namespace, discipline, COUNT(*) FROM vector_entries GROUP BY model_api, namespace, discipline"
                ).fetchall()
        per_model: Dict[str, Dict[str, Any]] = {}
        total = 0
        for m_api, ns, disc, cnt in rows:
            total += int(cnt)
            entry = per_model.setdefault(
                str(m_api),
                {"total_vectors": 0, "namespaces": {}, "disciplines": {}},
            )
            entry["total_vectors"] += int(cnt)
            entry["namespaces"][str(ns)] = entry["namespaces"].get(str(ns), 0) + int(cnt)
            entry["disciplines"][str(disc)] = entry["disciplines"].get(str(disc), 0) + int(cnt)
        return {"total_vectors": total, "models": per_model}
