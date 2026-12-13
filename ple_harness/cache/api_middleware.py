"""In-between Redis L1 / SQLite L2 encrypted API caching middleware."""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, Optional, Tuple

from ..cache.hybrid_cache import HybridEncryptedCache
from ..security.audit import TamperEvidentAuditLedger


class RedisAPICacheMiddleware:
    """Intercepts HTTP/MCP/Model API requests via Redis L1 before hitting compute or external LLMs."""

    def __init__(
        self,
        cache: HybridEncryptedCache,
        *,
        audit: Optional[TamperEvidentAuditLedger] = None,
        namespace: str = "api_gateway",
    ) -> None:
        self.cache = cache
        self.audit = audit
        self.namespace = namespace
        self._lock = threading.Lock()
        self.api_hits = 0
        self.api_misses = 0
        self.per_model_stats: Dict[str, Dict[str, int]] = {}

    def _record_stat(self, model_api: str, hit: bool) -> None:
        with self._lock:
            if hit:
                self.api_hits += 1
            else:
                self.api_misses += 1
            bucket = self.per_model_stats.setdefault(model_api, {"hits": 0, "misses": 0})
            if hit:
                bucket["hits"] += 1
            else:
                bucket["misses"] += 1

    def execute_cached(
        self,
        *,
        route: str,
        payload: Dict[str, Any],
        compute_fn: Callable[[], Dict[str, Any]],
        model_api: str = "global",
        ttl_sec: Optional[int] = None,
        bypass_cache: bool = False,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Check Redis L1 -> SQLite L2 for cached API response, compute on miss, and write back."""
        clean_model = (model_api or "global").strip()
        ns = f"{self.namespace}:{route}"
        cache_key_obj = {"route": route, "model_api": clean_model, "payload": payload}
        backend = "redis" if self.cache.l1.is_redis_active else "memory-lru"

        if not bypass_cache:
            before_l1 = self.cache.stats.l1_hits
            cached = self.cache.get(ns, cache_key_obj)
            if cached is not None and isinstance(cached, dict):
                self._record_stat(clean_model, hit=True)
                layer = "redis_l1" if self.cache.stats.l1_hits > before_l1 else "sqlite_l2"
                meta = {
                    "hit": True,
                    "layer": layer,
                    "backend": backend,
                    "route": route,
                    "model_api": clean_model,
                }
                return {**cached, "_cache": meta}, meta

        result = compute_fn()
        self._record_stat(clean_model, hit=False)

        cacheable = isinstance(result, dict) and result.get("ok", True) is not False and "error" not in result
        stored_key = ""
        if cacheable and not bypass_cache:
            stored_key = self.cache.set(ns, cache_key_obj, result, ttl_sec=ttl_sec)
            if self.audit is not None:
                self.audit.record(
                    session_id="api_cache",
                    event_type="api_cache_store",
                    payload={"route": route, "model_api": clean_model, "key_prefix": stored_key[:16]},
                )

        meta = {
            "hit": False,
            "layer": "compute",
            "backend": backend,
            "route": route,
            "model_api": clean_model,
            "cache_key": stored_key[:16],
        }
        return ({**result, "_cache": meta} if isinstance(result, dict) else result), meta

    def stats_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            total = self.api_hits + self.api_misses
            return {
                "api_hits": self.api_hits,
                "api_misses": self.api_misses,
                "api_hit_rate": round(self.api_hits / total, 4) if total else 0.0,
                "redis_active": self.cache.l1.is_redis_active,
                "backend": "redis" if self.cache.l1.is_redis_active else "memory-lru",
                "per_model": dict(self.per_model_stats),
                "cache_stats": self.cache.telemetry_snapshot(),
            }
