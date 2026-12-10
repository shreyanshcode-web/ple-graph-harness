from __future__ import annotations

import os
from pathlib import Path

from ple_harness.adapters import PLEMemoryMCPServer, resolve_external_driver
from ple_harness.cache import HybridEncryptedCache, RedisL1Cache, SQLiteL2Store
from ple_harness.config import SPONSORED_MODEL_FAMILIES
from ple_harness.memory import GraphMemoryTools, GraphMemoryUpdater, LocalTemporalGraph
from ple_harness.models import (
    AnthropicProvider,
    GeminiProvider,
    MockEchoProvider,
    OpenAICompatibleProvider,
    resolve_model_provider,
)
from ple_harness.security import CryptoEnvelope, TamperEvidentAuditLedger


def test_all_11_sponsored_models_and_custom_providers_route_cleanly() -> None:
    assert len(SPONSORED_MODEL_FAMILIES) == 11
    for model_api, family in SPONSORED_MODEL_FAMILIES.items():
        provider = resolve_model_provider(model_api)
        if family == "gemini":
            assert isinstance(provider, GeminiProvider)
        elif family == "anthropic":
            assert isinstance(provider, AnthropicProvider)
        else:
            assert isinstance(provider, OpenAICompatibleProvider)

    assert isinstance(resolve_model_provider("ollama/llama3.3"), OpenAICompatibleProvider)
    assert isinstance(resolve_model_provider("anthropic/claude-opus-5-5"), AnthropicProvider)
    assert isinstance(resolve_model_provider("gemini/gemini-2.5-pro"), GeminiProvider)
    assert isinstance(resolve_model_provider("mock/ple-deterministic"), MockEchoProvider)


def test_mcp_server_and_external_driver_registry(tmp_path: Path) -> None:
    crypto = CryptoEnvelope(master_key=os.urandom(32))
    cache = HybridEncryptedCache(RedisL1Cache(crypto), SQLiteL2Store(tmp_path / "mcp.db", crypto))
    graph = LocalTemporalGraph("mcp_test", cache)
    updater = GraphMemoryUpdater(graph)
    tools = GraphMemoryTools(graph)
    audit = TamperEvidentAuditLedger(tmp_path / "mcp_audit.db", crypto)

    mcp = PLEMemoryMCPServer(graph_tools=tools, updater=updater, audit=audit, session_id="mcp-s1")

    init_resp = mcp.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp["result"]["serverInfo"]["name"] == "ple-graph-memory-mcp"

    list_resp = mcp.handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    tool_names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {"graph_insight_forge", "graph_panorama_search", "clash_detect_3d", "audit_verify_chain"}.issubset(tool_names)

    ingest_resp = mcp.handle_rpc(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "graph_ingest_episode",
                "arguments": {"source_ref": "E-301", "content": "Feeder voltage = 480 V per NEC 210.19"},
            },
        }
    )
    assert ingest_resp["result"]["structuredContent"]["flushed"] == 1

    verify_resp = mcp.handle_rpc(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "audit_verify_chain", "arguments": {}},
        }
    )
    assert verify_resp["result"]["structuredContent"]["valid"] is True

    assert resolve_external_driver("native") is None
    assert resolve_external_driver("claude-code").driver_name == "claude-code"
    assert resolve_external_driver("gemini-cli").driver_name == "gemini-cli"
    assert resolve_external_driver("codex").driver_name == "codex"
    assert resolve_external_driver("http://127.0.0.1:9000/run").driver_name == "external-http-agent"
