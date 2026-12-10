"""Tamper-evident hash-chained and HMAC-signed execution audit ledger."""

from __future__ import annotations

from contextlib import closing
import hashlib
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .crypto import CryptoEnvelope, canonical_json_bytes, sha256_digest


GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class AuditEntry:
    seq: int
    timestamp: str
    session_id: str
    event_type: str
    payload_hash: str
    prev_hash: str
    entry_hash: str
    signature: str
    kid: str
    payload: Dict[str, Any]


def _merkle_root(hashes: List[str]) -> str:
    """Compute binary Merkle root over hex entry hashes."""
    if not hashes:
        return GENESIS_HASH
    layer = list(hashes)
    while len(layer) > 1:
        if len(layer) % 2 == 1:
            layer.append(layer[-1])
        next_layer: List[str] = []
        for i in range(0, len(layer), 2):
            combined = f"{layer[i]}:{layer[i + 1]}".encode("utf-8")
            next_layer.append(hashlib.sha256(combined).hexdigest())
        layer = next_layer
    return layer[0]


class TamperEvidentAuditLedger:
    """Append-only SQLite + HMAC-SHA256 hash-chained audit trail."""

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
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            with closing(self._connect()) as conn, conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS audit_ledger (
                        seq INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        payload_hash TEXT NOT NULL,
                        prev_hash TEXT NOT NULL,
                        entry_hash TEXT NOT NULL,
                        signature TEXT NOT NULL,
                        kid TEXT NOT NULL,
                        encrypted_payload TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_audit_session ON audit_ledger(session_id, seq)"
                )

    def record(
        self,
        *,
        session_id: str,
        event_type: str,
        payload: Dict[str, Any],
    ) -> AuditEntry:
        """Append one cryptographically chained and signed audit record."""
        timestamp = datetime.now(timezone.utc).isoformat()
        payload_bytes = canonical_json_bytes(payload)
        payload_hash = sha256_digest(payload_bytes)
        encrypted_payload = self.crypto.encrypt_json(
            payload, purpose="audit", context=session_id
        )

        with self._lock:
            with closing(self._connect()) as conn, conn:
                row = conn.execute(
                    "SELECT seq, entry_hash FROM audit_ledger ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                prev_hash = row[1] if row else GENESIS_HASH
                next_seq = (row[0] + 1) if row else 1

                chain_material = (
                    f"{prev_hash}|{next_seq}|{timestamp}|{session_id}|{event_type}|{payload_hash}"
                )
                entry_hash = sha256_digest(chain_material)
                kid = self.crypto.active_kid
                signature = self.crypto.sign_hmac(entry_hash, purpose="audit", kid=kid)

                conn.execute(
                    """
                    INSERT INTO audit_ledger (
                        seq, timestamp, session_id, event_type,
                        payload_hash, prev_hash, entry_hash, signature, kid, encrypted_payload
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        next_seq,
                        timestamp,
                        session_id,
                        event_type,
                        payload_hash,
                        prev_hash,
                        entry_hash,
                        signature,
                        kid,
                        encrypted_payload,
                    ),
                )

        return AuditEntry(
            seq=next_seq,
            timestamp=timestamp,
            session_id=session_id,
            event_type=event_type,
            payload_hash=payload_hash,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            signature=signature,
            kid=kid,
            payload=payload,
        )

    def verify_chain(self) -> Dict[str, Any]:
        """Verify every link, payload hash, AEAD envelope, and HMAC signature."""
        with self._lock:
            with closing(self._connect()) as conn:
                rows = conn.execute(
                    """
                    SELECT seq, timestamp, session_id, event_type, payload_hash,
                           prev_hash, entry_hash, signature, kid, encrypted_payload
                    FROM audit_ledger
                    ORDER BY seq ASC
                    """
                ).fetchall()

        expected_prev = GENESIS_HASH
        expected_seq = 1
        entry_hashes: List[str] = []

        for row in rows:
            (
                seq,
                timestamp,
                session_id,
                event_type,
                payload_hash,
                prev_hash,
                entry_hash,
                signature,
                kid,
                encrypted_payload,
            ) = row

            if seq != expected_seq:
                return {
                    "valid": False,
                    "error": f"Sequence gap at seq={seq} (expected {expected_seq})",
                    "verified_count": len(entry_hashes),
                }
            if prev_hash != expected_prev:
                return {
                    "valid": False,
                    "error": f"Broken hash chain at seq={seq}",
                    "verified_count": len(entry_hashes),
                }

            try:
                decrypted = self.crypto.decrypt_json(
                    encrypted_payload,
                    expected_purpose="audit",
                    expected_context=session_id,
                )
            except Exception as exc:
                return {
                    "valid": False,
                    "error": f"AEAD decryption failed at seq={seq}: {exc}",
                    "verified_count": len(entry_hashes),
                }

            actual_payload_hash = sha256_digest(canonical_json_bytes(decrypted))
            if actual_payload_hash != payload_hash:
                return {
                    "valid": False,
                    "error": f"Payload digest mismatch at seq={seq}",
                    "verified_count": len(entry_hashes),
                }

            expected_entry_hash = sha256_digest(
                f"{prev_hash}|{seq}|{timestamp}|{session_id}|{event_type}|{payload_hash}"
            )
            if expected_entry_hash != entry_hash:
                return {
                    "valid": False,
                    "error": f"Entry hash tampered at seq={seq}",
                    "verified_count": len(entry_hashes),
                }

            if not self.crypto.verify_hmac(entry_hash, signature, purpose="audit", kid=kid):
                return {
                    "valid": False,
                    "error": f"HMAC signature invalid at seq={seq}",
                    "verified_count": len(entry_hashes),
                }

            entry_hashes.append(entry_hash)
            expected_prev = entry_hash
            expected_seq += 1

        return {
            "valid": True,
            "verified_count": len(entry_hashes),
            "head_hash": expected_prev,
            "merkle_root": _merkle_root(entry_hashes),
        }

    def recent_entries(self, session_id: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        """Return recent decrypted audit records (safe for telemetry)."""
        with self._lock:
            with closing(self._connect()) as conn:
                if session_id:
                    rows = conn.execute(
                        """
                        SELECT seq, timestamp, session_id, event_type, entry_hash, kid, encrypted_payload
                        FROM audit_ledger WHERE session_id = ? ORDER BY seq DESC LIMIT ?
                        """,
                        (session_id, limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT seq, timestamp, session_id, event_type, entry_hash, kid, encrypted_payload
                        FROM audit_ledger ORDER BY seq DESC LIMIT ?
                        """,
                        (limit,),
                    ).fetchall()

        out: List[Dict[str, Any]] = []
        for seq, ts, sid, etype, ehash, kid, enc in rows:
            try:
                payload = self.crypto.decrypt_json(
                    enc, expected_purpose="audit", expected_context=sid
                )
            except Exception:
                payload = {"_decrypt_error": True}
            out.append(
                {
                    "seq": seq,
                    "timestamp": ts,
                    "session_id": sid,
                    "event_type": etype,
                    "entry_hash": ehash,
                    "kid": kid,
                    "payload": payload,
                }
            )
        return out
