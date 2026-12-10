"""Authenticated envelope encryption, HKDF-SHA512 key hierarchy, and content hashing.

Provides:
- AES-256-GCM and ChaCha20-Poly1305 AEAD encryption with Associated Authenticated Data (AAD)
- HKDF-SHA512 domain-separated subkey derivation (`cache`, `sqlite`, `audit`, `ipc`)
- Scrypt passphrase key derivation (for password-protected key export/import)
- Key-ring rotation (`kid` envelope headers) without invalidating existing records
- Deterministic SHA-256 and BLAKE2b digests over canonical JSON
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path
from typing import Any, Dict, Optional

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt


class SecurityError(RuntimeError):
    """Raised when cryptographic verification, decryption, or key management fails."""


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize arbitrary Python structures deterministically for hashing and signing."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")


def sha256_digest(data: bytes | str) -> str:
    """Return lowercase hexadecimal SHA-256 digest."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def blake2b_digest(
    data: bytes | str,
    *,
    digest_size: int = 32,
    key: Optional[bytes] = None,
    person: bytes = b"ple-harness-v1",
) -> str:
    """Return keyed or unkeyed BLAKE2b digest with domain personalization."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    h = hashlib.blake2b(
        raw,
        digest_size=digest_size,
        key=key or b"",
        person=person[:16],
    )
    return h.hexdigest()


def _b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64u_decode(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


class CryptoEnvelope:
    """Envelope AEAD cipher manager with HKDF-SHA512 subkey separation and key rotation."""

    ENVELOPE_PREFIX = "PLE1|"
    SUPPORTED_ALGS = ("aes-256-gcm", "chacha20-poly1305")
    DEFAULT_PURPOSES = ("cache", "sqlite", "audit", "ipc")

    def __init__(
        self,
        *,
        master_key: Optional[bytes] = None,
        master_key_b64: Optional[str] = None,
        keystore_path: Optional[Path] = None,
        cipher_suite: str = "aes-256-gcm",
    ) -> None:
        if cipher_suite not in self.SUPPORTED_ALGS:
            raise ValueError(f"Unsupported cipher suite: {cipher_suite}")
        self.cipher_suite = cipher_suite
        self._keystore_path = Path(keystore_path) if keystore_path else None
        self._keyring: Dict[str, bytes] = {}
        self._active_kid: str = "k1"

        if master_key is not None:
            if len(master_key) < 32:
                raise SecurityError("Master key must be at least 32 bytes (256 bits)")
            self._keyring["k1"] = master_key[:32]
        elif master_key_b64:
            decoded = _b64u_decode(master_key_b64.strip())
            if len(decoded) < 32:
                raise SecurityError("Decoded PLE_MASTER_KEY must be at least 32 bytes")
            self._keyring["k1"] = decoded[:32]
        elif self._keystore_path is not None:
            self._load_or_create_keystore()
        else:
            self._keyring["k1"] = os.urandom(32)

    @classmethod
    def from_passphrase(
        cls,
        passphrase: str,
        *,
        salt: Optional[bytes] = None,
        cipher_suite: str = "aes-256-gcm",
    ) -> tuple["CryptoEnvelope", bytes]:
        """Derive a master key from a user passphrase using Scrypt (RFC 7914)."""
        salt_bytes = salt or os.urandom(16)
        kdf = Scrypt(salt=salt_bytes, length=32, n=2**14, r=8, p=1)
        master_key = kdf.derive(passphrase.encode("utf-8"))
        return cls(master_key=master_key, cipher_suite=cipher_suite), salt_bytes

    def _load_or_create_keystore(self) -> None:
        assert self._keystore_path is not None
        if self._keystore_path.exists():
            raw = json.loads(self._keystore_path.read_text(encoding="utf-8"))
            self._active_kid = raw["active_kid"]
            self._keyring = {
                kid: _b64u_decode(val) for kid, val in raw["keys"].items()
            }
            return

        self._active_kid = "k1"
        self._keyring = {"k1": os.urandom(32)}
        self._persist_keystore()

    def _persist_keystore(self) -> None:
        if self._keystore_path is None:
            return
        self._keystore_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "active_kid": self._active_kid,
            "keys": {kid: _b64u_encode(key) for kid, key in self._keyring.items()},
        }
        self._keystore_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        try:
            os.chmod(self._keystore_path, 0o600)
        except OSError:
            pass

    @property
    def active_kid(self) -> str:
        return self._active_kid

    def rotate_key(self) -> str:
        """Generate a new 256-bit master key in the keyring while keeping old keys for decryption."""
        next_index = len(self._keyring) + 1
        new_kid = f"k{next_index}_{secrets.token_hex(3)}"
        self._keyring[new_kid] = os.urandom(32)
        self._active_kid = new_kid
        self._persist_keystore()
        return new_kid

    def derive_subkey(self, purpose: str, *, kid: Optional[str] = None, length: int = 32) -> bytes:
        """Derive a domain-separated subkey via HKDF-SHA512."""
        target_kid = kid or self._active_kid
        master = self._keyring.get(target_kid)
        if master is None:
            raise SecurityError(f"Unknown key ID: {target_kid}")
        info = f"ple-harness:{purpose}:v1:{target_kid}".encode("utf-8")
        hkdf = HKDF(
            algorithm=hashes.SHA512(),
            length=length,
            salt=b"ple-graph-harness-hkdf-salt-2026",
            info=info,
        )
        return hkdf.derive(master)

    def _get_cipher(self, alg: str, subkey: bytes) -> AESGCM | ChaCha20Poly1305:
        if alg == "aes-256-gcm":
            return AESGCM(subkey)
        if alg == "chacha20-poly1305":
            return ChaCha20Poly1305(subkey)
        raise SecurityError(f"Unsupported cipher algorithm: {alg}")

    def encrypt_bytes(
        self,
        plaintext: bytes,
        *,
        purpose: str = "cache",
        context: str = "global",
        alg: Optional[str] = None,
    ) -> str:
        """Encrypt raw bytes into a versioned AEAD envelope bound to purpose and context AAD."""
        use_alg = alg or self.cipher_suite
        kid = self._active_kid
        subkey = self.derive_subkey(purpose, kid=kid)
        nonce = os.urandom(12)
        header = {"v": 1, "alg": use_alg, "kid": kid, "p": purpose, "ctx": context}
        header_bytes = canonical_json_bytes(header)
        aad = f"{purpose}|{context}|{kid}|{use_alg}".encode("utf-8")

        cipher = self._get_cipher(use_alg, subkey)
        ct = cipher.encrypt(nonce, plaintext, aad)
        return (
            f"{self.ENVELOPE_PREFIX}"
            f"{_b64u_encode(header_bytes)}.{_b64u_encode(nonce)}.{_b64u_encode(ct)}"
        )

    def decrypt_bytes(
        self,
        envelope: str,
        *,
        expected_purpose: Optional[str] = None,
        expected_context: Optional[str] = None,
    ) -> bytes:
        """Verify tag & AAD and decrypt an AEAD envelope."""
        if not isinstance(envelope, str) or not envelope.startswith(self.ENVELOPE_PREFIX):
            raise SecurityError("Invalid encrypted envelope prefix")
        body = envelope[len(self.ENVELOPE_PREFIX) :]
        parts = body.split(".")
        if len(parts) != 3:
            raise SecurityError("Malformed encrypted envelope structure")

        try:
            header = json.loads(_b64u_decode(parts[0]).decode("utf-8"))
            nonce = _b64u_decode(parts[1])
            ct = _b64u_decode(parts[2])
        except Exception as exc:
            raise SecurityError(f"Corrupted envelope encoding: {exc}") from exc

        alg = header.get("alg")
        kid = header.get("kid")
        purpose = header.get("p")
        context = header.get("ctx")

        if expected_purpose is not None and purpose != expected_purpose:
            raise SecurityError(f"Purpose mismatch: expected {expected_purpose}, got {purpose}")
        if expected_context is not None and context != expected_context:
            raise SecurityError(f"Context AAD mismatch: expected {expected_context}, got {context}")

        subkey = self.derive_subkey(str(purpose), kid=str(kid))
        aad = f"{purpose}|{context}|{kid}|{alg}".encode("utf-8")
        cipher = self._get_cipher(str(alg), subkey)
        try:
            return cipher.decrypt(nonce, ct, aad)
        except InvalidTag as exc:
            raise SecurityError("AEAD authentication tag verification failed (tampered ciphertext)") from exc

    def encrypt_json(
        self,
        payload: Any,
        *,
        purpose: str = "cache",
        context: str = "global",
        alg: Optional[str] = None,
    ) -> str:
        """Encrypt any JSON-serializable object."""
        return self.encrypt_bytes(
            canonical_json_bytes(payload),
            purpose=purpose,
            context=context,
            alg=alg,
        )

    def decrypt_json(
        self,
        envelope: str,
        *,
        expected_purpose: Optional[str] = None,
        expected_context: Optional[str] = None,
    ) -> Any:
        """Decrypt and deserialize a JSON envelope."""
        raw = self.decrypt_bytes(
            envelope,
            expected_purpose=expected_purpose,
            expected_context=expected_context,
        )
        return json.loads(raw.decode("utf-8"))

    def sign_hmac(self, message: bytes | str, *, purpose: str = "audit", kid: Optional[str] = None) -> str:
        """Compute HMAC-SHA256 signature using domain-separated subkey."""
        raw = message.encode("utf-8") if isinstance(message, str) else message
        key = self.derive_subkey(purpose, kid=kid)
        return hmac.new(key, raw, hashlib.sha256).hexdigest()

    def verify_hmac(
        self,
        message: bytes | str,
        signature_hex: str,
        *,
        purpose: str = "audit",
        kid: Optional[str] = None,
    ) -> bool:
        """Constant-time HMAC-SHA256 verification."""
        expected = self.sign_hmac(message, purpose=purpose, kid=kid)
        return hmac.compare_digest(expected, signature_hex)

    def keyed_cache_id(self, namespace: str, key_material: Any) -> str:
        """Produce a collision-resistant, keyed BLAKE2b cache identifier."""
        cache_key = self.derive_subkey("cache")[:32]
        digest = blake2b_digest(
            canonical_json_bytes({"ns": namespace, "k": key_material}),
            digest_size=24,
            key=cache_key,
            person=b"ple-cache-key",
        )
        return f"{namespace}:{digest}"
