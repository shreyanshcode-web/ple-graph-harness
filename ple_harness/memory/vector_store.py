"""Persistent AEAD-encrypted Vector Database with Redis L1 query/embedding caching."""

from __future__ import annotations

import hashlib
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

from ..cache.hybrid_cache import HybridEncryptedCache
from ..security.crypto import sha256_digest


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_\.\-/]+")


def _local_dense_embedding(text: str, dim: int = 256) -> np.ndarray:
    """Compute a deterministic L2-normalized dense vector via signed multi-scale feature hashing."""
    vec = np.zeros(dim, dtype=np.float32)
    raw = (text or "").lower().strip()
    if not raw:
        return vec

    tokens = _TOKEN_RE.findall(raw)
    features: List[tuple[str, float]] = []
    for i, tok in enumerate(tokens):
        weight = 1.6 if any(ch.isdigit() for ch in tok) else 1.0
        features.append((f"w:{tok}", weight))
        if i + 1 < len(tokens):
            features.append((f"bg:{tok}_{tokens[i + 1]}", 1.25))
        if len(tok) >= 4:
            for j in range(len(tok) - 2):
                features.append((f"c3:{tok[j:j + 3]}", 0.45))

    for feat, w in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += np.float32(sign * w)

    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec = vec / np.float32(norm)
    return vec


class EncryptedVectorStore:
    """Per-model persistent Vector DB backed by SQLite WAL (`vector_entries`), AES-GCM/ChaCha20, and Redis L1."""

    def __init__(
        self,
        cache: HybridEncryptedCache,
        *,
        dim: int = 256,
        embed_model: str = "gemini-embedding-2",
    ) -> None:
        self.cache = cache
        self.l2 = cache.l2
        self.dim = max(32, int(dim))
        self.embed_model = embed_model

    def embed_text(
        self,
        text: str,
        *,
        gemini_api_key: Optional[str] = None,
    ) -> tuple[np.ndarray, str]:
        """Return `(unit_float32_vector, backend_name)` with Redis L1 embedding caching."""
        norm_text = (text or "").strip()
        cache_key = {"m": self.embed_model, "dim": self.dim, "h": sha256_digest(norm_text)}
        cached = self.cache.get("vector_embeddings", cache_key)
        if cached is not None and isinstance(cached.get("vec"), list):
            arr = np.asarray(cached["vec"], dtype=np.float32)
            if arr.shape == (self.dim,):
                return arr, f"{cached.get('backend', 'local')}:cached"

        api_key = (
            gemini_api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        ).strip()

        vec: Optional[np.ndarray] = None
        backend = "local-dense-hash-256"

        if (
            api_key
            and api_key != "ple-proxy-token"
            and os.environ.get("PLE_OFFLINE_EMBEDDINGS", "").lower() not in ("1", "true", "yes")
            and not os.environ.get("PYTEST_CURRENT_TEST")
        ):
            try:
                from google import genai

                base_url = os.environ.get("GOOGLE_GEMINI_BASE_URL", "").strip()
                kwargs: Dict[str, Any] = {"api_key": api_key}
                if base_url and base_url != "https://generativelanguage.googleapis.com":
                    kwargs["http_options"] = {"base_url": base_url}
                client = genai.Client(**kwargs)
                resp = client.models.embed_content(
                    model=self.embed_model,
                    contents=[norm_text[:6000]],
                    config={"output_dimensionality": self.dim},
                )
                emb_list = getattr(resp, "embeddings", None) or []
                if emb_list and getattr(emb_list[0], "values", None):
                    raw_arr = np.asarray(emb_list[0].values, dtype=np.float32)
                    if raw_arr.shape == (self.dim,):
                        nrm = float(np.linalg.norm(raw_arr))
                        vec = (raw_arr / np.float32(nrm)) if nrm > 1e-8 else raw_arr
                        backend = self.embed_model
            except Exception:
                vec = None

        if vec is None:
            vec = _local_dense_embedding(norm_text, dim=self.dim)

        self.cache.set(
            "vector_embeddings",
            cache_key,
            {"backend": backend, "vec": [float(x) for x in vec.tolist()]},
        )
        return vec, backend

    def upsert(
        self,
        text: str,
        *,
        model_api: str = "global",
        namespace: str = "episodes",
        discipline: str = "general_engineering",
        source_ref: str = "harness",
        metadata: Optional[Dict[str, Any]] = None,
        gemini_api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Embed text, encrypt payload, store in SQLite WAL vector table, and refresh Redis query caches."""
        clean_model = (model_api or "global").strip()
        clean_ns = (namespace or "episodes").strip()
        clean_disc = (discipline or "general_engineering").strip()
        content_hash = sha256_digest(f"{clean_model}|{clean_ns}|{text}")

        existing_id = self.l2.vector_find_by_hash(clean_model, clean_ns, content_hash)
        if existing_id:
            return {
                "status": "duplicate_skipped",
                "vector_id": existing_id,
                "model_api": clean_model,
                "namespace": clean_ns,
                "dim": self.dim,
            }

        vec, backend = self.embed_text(text, gemini_api_key=gemini_api_key)
        vid = str(uuid.uuid4())
        ts = datetime.now(timezone.utc).isoformat()
        payload = {
            "text": text,
            "model_api": clean_model,
            "namespace": clean_ns,
            "discipline": clean_disc,
            "source_ref": source_ref,
            "embed_backend": backend,
            "metadata": dict(metadata or {}),
        }
        self.l2.vector_upsert(
            vector_id=vid,
            model_api=clean_model,
            namespace=clean_ns,
            discipline=clean_disc,
            source_ref=source_ref,
            content_hash=content_hash,
            dim=self.dim,
            vector_bytes=vec.astype(np.float32).tobytes(),
            created_at=ts,
            payload=payload,
        )
        self.cache.invalidate_namespace(f"vector_search:{clean_model}")
        self.cache.invalidate_namespace("vector_search:__all__")
        return {
            "status": "indexed",
            "vector_id": vid,
            "model_api": clean_model,
            "namespace": clean_ns,
            "discipline": clean_disc,
            "dim": self.dim,
            "embed_backend": backend,
        }

    def search(
        self,
        query: str,
        *,
        model_api: Optional[str] = None,
        namespace: Optional[str] = None,
        discipline: Optional[str] = None,
        top_k: int = 8,
        min_score: float = 0.05,
        gemini_api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Semantic k-NN cosine retrieval over encrypted vectors with Redis L1 result caching."""
        ns_cache = f"vector_search:{model_api or '__all__'}"
        cache_key = {
            "q": (query or "").strip(),
            "model_api": model_api or "",
            "namespace": namespace or "",
            "discipline": discipline or "",
            "top_k": int(top_k),
            "min_score": float(min_score),
        }
        cached = self.cache.get(ns_cache, cache_key)
        if cached is not None:
            return {**cached, "cache_hit": True}

        q_vec, q_backend = self.embed_text(query, gemini_api_key=gemini_api_key)
        candidates = self.l2.vector_fetch_candidates(
            model_api=model_api,
            namespace=namespace,
            discipline=discipline,
        )
        if not candidates:
            empty_res = {
                "query": query,
                "model_api": model_api or "all",
                "results": [],
                "total_scanned": 0,
                "embed_backend": q_backend,
                "cache_hit": False,
            }
            return empty_res

        valid_rows: List[Dict[str, Any]] = []
        matrix_rows: List[np.ndarray] = []
        for row in candidates:
            if row["dim"] != self.dim:
                continue
            arr = np.frombuffer(row["vector_blob"], dtype=np.float32)
            if arr.shape != (self.dim,):
                continue
            valid_rows.append(row)
            matrix_rows.append(arr)

        if not matrix_rows:
            return {
                "query": query,
                "model_api": model_api or "all",
                "results": [],
                "total_scanned": len(candidates),
                "embed_backend": q_backend,
                "cache_hit": False,
            }

        mat = np.vstack(matrix_rows)
        sims = mat @ q_vec.astype(np.float32)
        order = np.argsort(-sims)[: max(1, int(top_k))]

        hits: List[Dict[str, Any]] = []
        for idx in order:
            score = float(sims[int(idx)])
            if score < min_score:
                continue
            row = valid_rows[int(idx)]
            pl = row["payload"]
            hits.append(
                {
                    "vector_id": row["vector_id"],
                    "model_api": row["model_api"],
                    "namespace": row["namespace"],
                    "discipline": row["discipline"],
                    "source_ref": row["source_ref"],
                    "score": round(score, 4),
                    "text": pl.get("text", ""),
                    "metadata": pl.get("metadata", {}),
                    "created_at": row["created_at"],
                }
            )

        out = {
            "query": query,
            "model_api": model_api or "all",
            "results": hits,
            "total_scanned": len(valid_rows),
            "embed_backend": q_backend,
            "cache_hit": False,
        }
        self.cache.set(ns_cache, cache_key, out)
        return out

    def model_statistics(self) -> Dict[str, Any]:
        stats = self.l2.vector_stats_by_model()
        stats["dim"] = self.dim
        stats["embed_model"] = self.embed_model
        return stats
