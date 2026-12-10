"""Redis L1 hot cache with automatic encrypted in-memory TTL-LRU fallback.

When running in Docker Compose (with Redis) or pointed at a Redis instance,
uses Redis for sub-millisecond encrypted cache hits and pub/sub telemetry.
When running inside an isolated PLE Stage 2 evaluation container without an
external Redis service, falls back seamlessly to an in-process thread-safe LRU.
"""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

from ..security.crypto import CryptoEnvelope


class RedisL1Cache:
    """Encrypted L1 cache backed by Redis with zero-config LRU fallback."""

    def __init__(
        self,
        crypto: CryptoEnvelope,
        *,
        redis_url: Optional[str] = None,
        redis_password: Optional[str] = None,
        max_items: int = 2048,
        default_ttl_sec: int = 3600,
    ) -> None:
        self.crypto = crypto
        self.max_items = max_items
        self.default_ttl_sec = default_ttl_sec
        self._lock = threading.Lock()
        self._lru: OrderedDict[str, Tuple[Optional[float], str]] = OrderedDict()
        self._client = None
        self._redis_connected = False

        if redis_url:
            self._try_connect_redis(redis_url, redis_password)

    def _try_connect_redis(self, redis_url: str, password: Optional[str]) -> None:
        try:
            import redis

            kwargs: Dict[str, Any] = {
                "decode_responses": True,
                "socket_connect_timeout": 0.4,
                "socket_timeout": 0.6,
            }
            if password:
                kwargs["password"] = password
            client = redis.Redis.from_url(redis_url, **kwargs)
            client.ping()
            self._client = client
            self._redis_connected = True
        except Exception:
            self._client = None
            self._redis_connected = False

    @property
    def is_redis_active(self) -> bool:
        return self._redis_connected and self._client is not None

    def make_key(self, namespace: str, raw_key: Any) -> str:
        return self.crypto.keyed_cache_id(namespace, raw_key)

    def get(self, namespace: str, raw_key: Any) -> Optional[Any]:
        key = self.make_key(namespace, raw_key)
        envelope: Optional[str] = None

        if self._client is not None:
            try:
                envelope = self._client.get(key)
            except Exception:
                self._redis_connected = False

        if envelope is None:
            with self._lock:
                entry = self._lru.get(key)
                if entry is not None:
                    exp, val = entry
                    if exp is not None and time.monotonic() > exp:
                        del self._lru[key]
                    else:
                        self._lru.move_to_end(key)
                        envelope = val

        if not envelope:
            return None

        try:
            return self.crypto.decrypt_json(
                envelope,
                expected_purpose="cache",
                expected_context=namespace,
            )
        except Exception:
            self.delete(namespace, raw_key)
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
        key = self.make_key(namespace, raw_key)
        envelope = self.crypto.encrypt_json(
            value, purpose="cache", context=namespace
        )

        if self._client is not None:
            try:
                if ttl > 0:
                    self._client.setex(key, ttl, envelope)
                else:
                    self._client.set(key, envelope)
            except Exception:
                self._redis_connected = False

        exp = (time.monotonic() + ttl) if ttl > 0 else None
        with self._lock:
            self._lru[key] = (exp, envelope)
            self._lru.move_to_end(key)
            while len(self._lru) > self.max_items:
                self._lru.popitem(last=False)

        return key

    def delete(self, namespace: str, raw_key: Any) -> None:
        key = self.make_key(namespace, raw_key)
        if self._client is not None:
            try:
                self._client.delete(key)
            except Exception:
                pass
        with self._lock:
            self._lru.pop(key, None)

    def clear_local(self) -> None:
        with self._lock:
            self._lru.clear()

    def publish_telemetry(self, channel: str, event: Dict[str, Any]) -> bool:
        """Broadcast live telemetry frames over Redis Pub/Sub if available."""
        if self._client is None:
            return False
        try:
            self._client.publish(channel, json.dumps(event, default=str))
            return True
        except Exception:
            return False
