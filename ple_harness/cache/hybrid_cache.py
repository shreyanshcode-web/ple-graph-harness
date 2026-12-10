"""Unified write-through / read-through L1 (Redis/LRU) + L2 (SQLite WAL) encrypted cache."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from .redis_l1 import RedisL1Cache
from .sqlite_l2 import SQLiteL2Store


@dataclass
class CacheStats:
    l1_hits: int = 0
    l2_hits: int = 0
    misses: int = 0
    writes: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.l1_hits + self.l2_hits + self.misses
        if total == 0:
            return 0.0
        return round((self.l1_hits + self.l2_hits) / total, 4)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "l1_hits": self.l1_hits,
            "l2_hits": self.l2_hits,
            "misses": self.misses,
            "writes": self.writes,
            "hit_rate": self.hit_rate,
        }


class HybridEncryptedCache:
    """Two-tier AEAD-encrypted cache with deterministic BLAKE2b keys."""

    def __init__(
        self,
        l1: RedisL1Cache,
        l2: SQLiteL2Store,
        *,
        default_ttl_sec: int = 3600,
    ) -> None:
        self.l1 = l1
        self.l2 = l2
        self.default_ttl_sec = default_ttl_sec
        self._lock = threading.Lock()
        self.stats = CacheStats()

    def get(self, namespace: str, raw_key: Any) -> Optional[Any]:
        val = self.l1.get(namespace, raw_key)
        if val is not None:
            with self._lock:
                self.stats.l1_hits += 1
            return val

        cache_key = self.l1.make_key(namespace, raw_key)
        val = self.l2.cache_get(cache_key, namespace)
        if val is not None:
            # Promote back to L1 Redis/LRU
            self.l1.set(namespace, raw_key, val, ttl_sec=self.default_ttl_sec)
            with self._lock:
                self.stats.l2_hits += 1
            return val

        with self._lock:
            self.stats.misses += 1
        return None

    def set(
        self,
        namespace: str,
        raw_key: Any,
        value: Any,
        *,
        ttl_sec: Optional[int] = None,
    ) -> str:
        ttl = self.default_ttl_sec if ttl_sec is None else ttl_sec
        cache_key = self.l1.set(namespace, raw_key, value, ttl_sec=ttl)
        self.l2.cache_set(cache_key, namespace, value, ttl_sec=ttl)
        with self._lock:
            self.stats.writes += 1
        return cache_key

    def get_or_compute(
        self,
        namespace: str,
        raw_key: Any,
        compute_fn: Callable[[], Any],
        *,
        ttl_sec: Optional[int] = None,
    ) -> Any:
        cached = self.get(namespace, raw_key)
        if cached is not None:
            return cached
        computed = compute_fn()
        self.set(namespace, raw_key, computed, ttl_sec=ttl_sec)
        return computed

    def invalidate_namespace(self, namespace: str) -> int:
        self.l1.clear_local()
        return self.l2.cache_invalidate_namespace(namespace)

    def telemetry_snapshot(self) -> Dict[str, Any]:
        snap = self.stats.to_dict()
        snap["redis_active"] = self.l1.is_redis_active
        return snap
