from __future__ import annotations

import os
from pathlib import Path

from ple_harness.cache import HybridEncryptedCache, RedisL1Cache, SQLiteL2Store
from ple_harness.security import CryptoEnvelope


def test_hybrid_encrypted_cache_l1_l2_promotion_and_invalidation(tmp_path: Path) -> None:
    crypto = CryptoEnvelope(master_key=os.urandom(32))
    # Pass unreachable redis URL to exercise automatic fallback safely
    l1 = RedisL1Cache(crypto, redis_url="redis://127.0.0.1:63999/0", max_items=64)
    assert l1.is_redis_active is False
    l2 = SQLiteL2Store(tmp_path / "cache.db", crypto)
    cache = HybridEncryptedCache(l1, l2, default_ttl_sec=600)

    cache.set("ns_calc", {"beam": "W24x68"}, {"moment_knm": 412.5})
    assert cache.get("ns_calc", {"beam": "W24x68"})["moment_knm"] == 412.5
    assert cache.stats.l1_hits == 1

    # Clear L1 so next read promotes from encrypted SQLite L2
    l1.clear_local()
    promoted = cache.get("ns_calc", {"beam": "W24x68"})
    assert promoted["moment_knm"] == 412.5
    assert cache.stats.l2_hits == 1

    # Ensure raw SQLite file stores AEAD ciphertext, not plaintext
    import sqlite3

    with sqlite3.connect(str(tmp_path / "cache.db")) as conn:
        raw_val = conn.execute("SELECT encrypted_value FROM l2_cache LIMIT 1").fetchone()[0]
    assert raw_val.startswith("PLE1|")
    assert "412.5" not in raw_val

    deleted = cache.invalidate_namespace("ns_calc")
    assert deleted == 1
    assert cache.get("ns_calc", {"beam": "W24x68"}) is None
