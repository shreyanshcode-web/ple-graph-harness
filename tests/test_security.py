from __future__ import annotations

import os
from pathlib import Path

import pytest

from ple_harness.security import (
    CryptoEnvelope,
    SandboxViolation,
    SecurityError,
    SecurityGuard,
    TamperEvidentAuditLedger,
    blake2b_digest,
    sha256_digest,
)


def test_aead_encryption_aes_and_chacha_with_key_rotation(tmp_path: Path) -> None:
    ks = tmp_path / "keystore.json"
    crypto = CryptoEnvelope(keystore_path=ks, cipher_suite="aes-256-gcm")

    env_aes = crypto.encrypt_json({"flow_gpm": 145, "sheet": "M-201"}, purpose="cache", context="sess1")
    assert env_aes.startswith("PLE1|")
    assert crypto.decrypt_json(env_aes, expected_purpose="cache", expected_context="sess1")["flow_gpm"] == 145

    # Rotate key and encrypt with ChaCha20-Poly1305
    old_kid = crypto.active_kid
    new_kid = crypto.rotate_key()
    assert new_kid != old_kid

    env_chacha = crypto.encrypt_json({"load_kn": 520}, purpose="sqlite", context="g1", alg="chacha20-poly1305")
    assert crypto.decrypt_json(env_chacha, expected_purpose="sqlite", expected_context="g1")["load_kn"] == 520
    # Old key data still decrypts cleanly after rotation
    assert crypto.decrypt_json(env_aes, expected_purpose="cache", expected_context="sess1")["sheet"] == "M-201"

    # AAD context mismatch must fail
    with pytest.raises(SecurityError):
        crypto.decrypt_json(env_aes, expected_purpose="cache", expected_context="wrong_session")

    # Tampered ciphertext must fail AEAD authentication tag
    corrupted = env_aes[:-4] + ("AAAA" if not env_aes.endswith("AAAA") else "BBBB")
    with pytest.raises(SecurityError):
        crypto.decrypt_json(corrupted, expected_purpose="cache", expected_context="sess1")


def test_scrypt_and_blake2b_deterministic_hashing() -> None:
    c1, salt = CryptoEnvelope.from_passphrase("ple-structural-secret")
    c2, _ = CryptoEnvelope.from_passphrase("ple-structural-secret", salt=salt)
    assert c1.derive_subkey("cache") == c2.derive_subkey("cache")
    assert c1.derive_subkey("cache") != c1.derive_subkey("audit")

    k1 = c1.keyed_cache_id("graph", {"q": "W24x68"})
    k2 = c2.keyed_cache_id("graph", {"q": "W24x68"})
    assert k1 == k2
    assert len(sha256_digest("abc")) == 64
    assert len(blake2b_digest("abc", digest_size=32)) == 64


def test_tamper_evident_audit_ledger_and_merkle(tmp_path: Path) -> None:
    crypto = CryptoEnvelope(master_key=os.urandom(32))
    ledger = TamperEvidentAuditLedger(tmp_path / "audit.db", crypto)

    e1 = ledger.record(session_id="s1", event_type="task_start", payload={"workdir": "/app"})
    e2 = ledger.record(session_id="s1", event_type="tool:exec", payload={"cmd": "ls"})
    assert e2.prev_hash == e1.entry_hash

    res = ledger.verify_chain()
    assert res["valid"] is True
    assert res["verified_count"] == 2
    assert res["head_hash"] == e2.entry_hash
    assert len(res["merkle_root"]) == 64

    # Tamper directly with SQLite row and confirm detection
    import sqlite3

    with sqlite3.connect(str(tmp_path / "audit.db")) as conn:
        conn.execute("UPDATE audit_ledger SET event_type = 'tampered' WHERE seq = 1")
    tampered = ledger.verify_chain()
    assert tampered["valid"] is False


def test_sandbox_guard_path_secrets_and_commands(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    guard = SecurityGuard([work], strict=True)

    safe = guard.resolve_safe_path("sub/drawing.ifc", base_dir=work)
    assert str(safe).startswith(str(work.resolve()))

    with pytest.raises(SandboxViolation):
        guard.resolve_safe_path("../../etc/passwd", base_dir=work)

    ok, _ = guard.inspect_command("python solve.py")
    assert ok is True
    ok_bad, reason = guard.inspect_command("cat .env")
    assert ok_bad is False and reason is not None

    sample_oai = "sk-" + "1234567890abcdef1234"
    sample_goog = "AIza" + "SyD12345678901234567890"
    masked = SecurityGuard.redact_secrets(f"OPENAI_API_KEY={sample_oai} and {sample_goog}")
    assert sample_oai not in masked
    assert sample_goog not in masked
    assert "AIzaSyD" not in masked
    assert SecurityGuard.constant_time_equals("tok_abc", "tok_abc") is True
