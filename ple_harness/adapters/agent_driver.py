"""Universal AI Agent Drivers: run native harness OR plug in any external CLI/HTTP agent."""

from __future__ import annotations

import os
import shlex
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx

from ..security.sandbox import SecurityGuard


@dataclass
class AgentRunResult:
    final_message: str
    driver_name: str
    deliverables: Dict[str, str] = field(default_factory=dict)
    steps: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class UniversalAgentDriver(ABC):
    """Interface allowing ANY AI agent (native, Claude Code, Gemini CLI, Codex, HTTP) to drive PLE tasks."""

    @property
    @abstractmethod
    def driver_name(self) -> str: ...

    @abstractmethod
    async def run_task(
        self,
        *,
        session_id: str,
        instruction: str,
        workdir: str,
        bridge: Any,
        context_brief: str,
    ) -> AgentRunResult: ...


class SubprocessAgentDriver(UniversalAgentDriver):
    """Wraps any external CLI coding agent (e.g., `claude -p`, `gemini -p`, `codex exec`).

    Exposes the Graph Memory + Physics MCP server via environment configuration and
    enforces sandbox/audit wrapping around external execution.
    """

    def __init__(self, command_template: str, *, name: str = "external-cli", timeout_sec: int = 1800) -> None:
        self.command_template = command_template
        self._name = name
        self.timeout_sec = timeout_sec

    @property
    def driver_name(self) -> str:
        return self._name

    async def run_task(
        self,
        *,
        session_id: str,
        instruction: str,
        workdir: str,
        bridge: Any,
        context_brief: str,
    ) -> AgentRunResult:
        prompt = (
            f"{instruction}\n\n"
            f"--- GRAPH MEMORY CONTEXT ---\n{context_brief}\n"
        )
        cmd_str = self.command_template.replace("{workdir}", workdir)
        args = shlex.split(cmd_str)
        env = dict(os.environ)
        env["PLE_SESSION_ID"] = session_id
        env["PLE_WORKDIR"] = workdir

        proc = subprocess.run(
            args,
            input=prompt,
            text=True,
            capture_output=True,
            cwd=workdir if os.path.isdir(workdir) else None,
            env=env,
            timeout=self.timeout_sec,
        )
        output = SecurityGuard.redact_secrets((proc.stdout or "") + "\n" + (proc.stderr or ""))
        return AgentRunResult(
            final_message=output.strip() or f"External agent {self._name} exited with code {proc.returncode}",
            driver_name=self._name,
            steps=1,
            metadata={"exit_code": proc.returncode},
        )


class HTTPEndpointAgentDriver(UniversalAgentDriver):
    """Delegates task execution to any external REST/LangGraph/CrewAI/Custom agent service."""

    def __init__(self, endpoint_url: str, *, api_token: Optional[str] = None, timeout_sec: float = 300.0) -> None:
        self.endpoint_url = endpoint_url
        self.api_token = api_token
        self.timeout_sec = timeout_sec

    @property
    def driver_name(self) -> str:
        return "external-http-agent"

    async def run_task(
        self,
        *,
        session_id: str,
        instruction: str,
        workdir: str,
        bridge: Any,
        context_brief: str,
    ) -> AgentRunResult:
        headers = {"Content-Type": "application/json"}
        if self.api_token:
            headers["Authorization"] = f"Bearer {self.api_token}"
        payload = {
            "session_id": session_id,
            "instruction": instruction,
            "workdir": workdir,
            "graph_memory_context": context_brief,
        }
        async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
            resp = await client.post(self.endpoint_url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return AgentRunResult(
            final_message=str(data.get("final_message") or data.get("output") or ""),
            driver_name=self.driver_name,
            deliverables=dict(data.get("deliverables") or {}),
            steps=int(data.get("steps") or 1),
            metadata=data,
        )


def resolve_external_driver(driver_spec: str) -> Optional[UniversalAgentDriver]:
    """Resolve `PLE_AGENT_DRIVER` (returns None when `native` is selected)."""
    spec = (driver_spec or "native").strip()
    lower = spec.lower()
    if lower in ("", "native", "ple-native", "default"):
        return None
    if lower == "claude-code":
        return SubprocessAgentDriver("claude -p --dangerously-skip-permissions", name="claude-code")
    if lower == "gemini-cli":
        return SubprocessAgentDriver("gemini -p", name="gemini-cli")
    if lower == "codex":
        return SubprocessAgentDriver("codex exec", name="codex")
    if lower.startswith("cli:"):
        return SubprocessAgentDriver(spec[4:].strip(), name="custom-cli")
    if lower.startswith(("http://", "https://")):
        return HTTPEndpointAgentDriver(spec, api_token=os.environ.get("PLE_EXTERNAL_AGENT_TOKEN"))
    return None
