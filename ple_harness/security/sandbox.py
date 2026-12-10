"""Sandbox guards: path confinement, command screening, secret redaction, and token checks."""

from __future__ import annotations

import hmac
import re
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


class SandboxViolation(PermissionError):
    """Raised when an operation violates path confinement or execution policy."""


_SECRET_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(AIza[0-9A-Za-z\-_]{20,})"),
    re.compile(r"(sk-[A-Za-z0-9\-_]{16,})"),
    re.compile(r"(Bearer\s+[A-Za-z0-9\-\._~\+/]+=*)", re.IGNORECASE),
    re.compile(
        r"((?:OPENAI|ANTHROPIC|GEMINI|MODEL|REDIS|MASTER)_?(?:API_?KEY|TOKEN|PASSWORD|SECRET)\s*[=:]\s*)([^\s\"']+)",
        re.IGNORECASE,
    ),
)

_DANGEROUS_COMMAND_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\brm\s+-rf\s+/\s*(?:$|[;&|])"), "Blocked destructive root deletion"),
    (re.compile(r":\(\)\s*\{\s*:\|:&\s*\};:"), "Blocked fork bomb pattern"),
    (re.compile(r"\bmkfs\b|\bdd\s+if=/dev/"), "Blocked raw block-device modification"),
    (re.compile(r"/proc/\d+/(?:environ|mem)"), "Blocked process environment/memory inspection"),
    (re.compile(r"\bcat\s+[^\n]*\.env\b"), "Blocked reading .env credential file"),
)


class SecurityGuard:
    """Zero-trust boundary helper for paths, shell commands, logs, and IPC tokens."""

    def __init__(
        self,
        allowed_roots: Optional[Sequence[Path]] = None,
        *,
        strict: bool = True,
    ) -> None:
        self.strict = strict
        self.allowed_roots: List[Path] = [
            Path(root).resolve() for root in (allowed_roots or [])
        ]

    def add_allowed_root(self, root: Path) -> None:
        resolved = Path(root).resolve()
        if resolved not in self.allowed_roots:
            self.allowed_roots.append(resolved)

    def resolve_safe_path(self, candidate: str | Path, *, base_dir: Optional[Path] = None) -> Path:
        """Resolve a relative or absolute path while preventing directory traversal outside roots."""
        raw = Path(candidate)
        if not raw.is_absolute() and base_dir is not None:
            raw = Path(base_dir) / raw
        resolved = raw.resolve()

        if not self.strict or not self.allowed_roots:
            return resolved

        for root in self.allowed_roots:
            try:
                resolved.relative_to(root)
                return resolved
            except ValueError:
                continue

        raise SandboxViolation(
            f"Path '{resolved}' escapes allowed sandbox roots: {[str(r) for r in self.allowed_roots]}"
        )

    def inspect_command(self, command: str) -> Tuple[bool, Optional[str]]:
        """Screen shell commands against dangerous host-escape or credential-leak patterns."""
        for pattern, reason in _DANGEROUS_COMMAND_PATTERNS:
            if pattern.search(command):
                if self.strict:
                    return False, reason
        return True, None

    @staticmethod
    def redact_secrets(text: str) -> str:
        """Mask accidental secret tokens before logging, caching, or telemetry emission."""
        if not text:
            return text
        masked = text
        for idx, pattern in enumerate(_SECRET_PATTERNS):
            if idx == 3:
                masked = pattern.sub(r"\1[REDACTED]", masked)
            else:
                masked = pattern.sub("[REDACTED]", masked)
        return masked

    @staticmethod
    def constant_time_equals(presented: str, expected: str) -> bool:
        """Timing-attack-resistant string comparison."""
        return hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8"))
