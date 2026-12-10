"""Standalone MCP stdio server allowing Claude Code, Gemini CLI, or Codex to use PLE Graph Memory."""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ple_harness.adapters.mcp_bridge import PLEMemoryMCPServer
from ple_harness.agent import PLEHarnessRuntime
from ple_harness.config import HarnessConfig
from ple_harness.memory.graph_engine import LocalTemporalGraph
from ple_harness.memory.graph_tools import GraphMemoryTools
from ple_harness.memory.updater import GraphMemoryUpdater
from ple_harness.models.registry import resolve_model_provider


def main() -> None:
    cfg = HarnessConfig.from_submission_yaml()
    runtime = PLEHarnessRuntime(cfg)
    session_id = os.environ.get("PLE_SESSION_ID", "mcp-stdio")
    graph = LocalTemporalGraph(f"ple_{session_id}", runtime.cache)
    model = resolve_model_provider(os.environ.get("MODEL_API", "mock/ple-deterministic"), cache=runtime.cache)
    tools = GraphMemoryTools(graph, model=model)
    updater = GraphMemoryUpdater(graph)
    server = PLEMemoryMCPServer(
        graph_tools=tools,
        updater=updater,
        audit=runtime.audit,
        sculta_runner=runtime.sculta,
        session_id=session_id,
    )
    server.serve_stdio()


if __name__ == "__main__":
    main()
