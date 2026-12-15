"""Runtime configuration for PLE Graph Harness.

Reads strictly from environment variables (never requires a `.env` file,
matching PLE Stage 2 container isolation where custom `.env` keys are blocked
and Google-sponsored proxy URLs are injected dynamically).
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional


SPONSORED_MODEL_FAMILIES: Dict[str, str] = {
    "google-cloud/gemini-4-carbon": "gemini",
    "google-cloud/gemini-4-neon": "gemini",
    "google-cloud/gemini-4-hydrogen": "gemini",
    "google-cloud/gemini-4-argon": "gemini",
    "google-cloud/gemini-3.8-flash": "gemini",
    "google-cloud/gemini-3.1-pro-preview": "gemini",
    "google-cloud/gemma-4-26b": "openai-compatible",
    "google-cloud/claude-opus-5-5": "anthropic",
    "google-cloud/gpt-oss-120b": "openai-compatible",
    "google-cloud/glm-5.2": "openai-compatible",
    "google-cloud/llama-4-maverick": "openai-compatible",
}


def _default_state_dir() -> Path:
    """Resolve writable runtime state directory compatible with read-only /opt/harness."""
    explicit = os.environ.get("PLE_STATE_DIR")
    if explicit:
        path = Path(explicit)
        path.mkdir(parents=True, exist_ok=True)
        return path

    home_dir = Path(os.environ.get("HOME") or Path.home())
    candidate = home_dir / ".ple_harness"
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        probe = candidate / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return candidate
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "ple_harness"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


@dataclass
class HarnessConfig:
    """Central runtime configuration for the PLE Agent Harness."""

    model_api: str = field(
        default_factory=lambda: os.environ.get("MODEL_API")
        or os.environ.get("PLE_MODEL_API")
        or "google-cloud/gemini-4-hydrogen"
    )
    agent_driver: str = field(
        default_factory=lambda: os.environ.get("PLE_AGENT_DRIVER", "native")
    )
    state_dir: Path = field(default_factory=_default_state_dir)

    # Redis & SQLite configuration
    redis_url: Optional[str] = field(
        default_factory=lambda: os.environ.get("REDIS_URL")
    )
    redis_password: Optional[str] = field(
        default_factory=lambda: os.environ.get("REDIS_PASSWORD")
    )
    sqlite_path: Optional[Path] = None
    l1_max_items: int = field(
        default_factory=lambda: int(os.environ.get("PLE_L1_MAX_ITEMS", "2048"))
    )
    cache_ttl_sec: int = field(
        default_factory=lambda: int(os.environ.get("PLE_CACHE_TTL_SEC", "3600"))
    )

    # Security configuration
    cipher_suite: str = field(
        default_factory=lambda: os.environ.get("PLE_CIPHER_SUITE", "aes-256-gcm")
    )
    master_key_b64: Optional[str] = field(
        default_factory=lambda: os.environ.get("PLE_MASTER_KEY")
    )
    telemetry_token: Optional[str] = field(
        default_factory=lambda: os.environ.get("PLE_TELEMETRY_TOKEN")
    )
    strict_sandbox: bool = field(
        default_factory=lambda: os.environ.get("PLE_STRICT_SANDBOX", "true").lower() == "true"
    )

    # Agent loop budgets
    max_steps: int = field(
        default_factory=lambda: int(os.environ.get("PLE_MAX_STEPS", "48"))
    )
    max_sub_queries: int = field(
        default_factory=lambda: int(os.environ.get("PLE_MAX_SUB_QUERIES", "5"))
    )
    telemetry_port: int = field(
        default_factory=lambda: int(os.environ.get("PLE_TELEMETRY_PORT", "8080"))
    )
    enable_telemetry_server: bool = field(
        default_factory=lambda: os.environ.get("PLE_ENABLE_TELEMETRY", "false").strip().lower() in ("true", "1", "yes")
    )

    def __post_init__(self) -> None:
        self.state_dir = Path(self.state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        if self.sqlite_path is None:
            env_db = os.environ.get("PLE_SQLITE_PATH")
            self.sqlite_path = Path(env_db) if env_db else (self.state_dir / "ple_memory.db")
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_submission_yaml(cls, yaml_path: Optional[Path] = None) -> "HarnessConfig":
        """Load default `model_api` from `submission.yaml` when env is unset."""
        cfg = cls()
        if "MODEL_API" in os.environ or "PLE_MODEL_API" in os.environ:
            return cfg
        candidate = yaml_path or Path(__file__).resolve().parent.parent / "submission.yaml"
        if candidate.exists():
            try:
                import yaml

                data = yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
                if isinstance(data, dict) and data.get("model_api"):
                    cfg.model_api = str(data["model_api"]).strip()
            except Exception:
                pass
        return cfg
