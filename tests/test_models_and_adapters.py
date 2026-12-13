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


def test_stage2_gateway_payload_guards_opus5_and_gemini4(monkeypatch) -> None:
    import httpx
    import ple_harness.models.providers as prov_mod

    captured_payloads = []

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, json=None):
            captured_payloads.append({"url": url, "json": json})
            if "/messages" in url:
                return httpx.Response(
                    200,
                    json={"content": [{"type": "text", "text": '{"ok": true}'}], "usage": {"input_tokens": 5, "output_tokens": 2}},
                    request=httpx.Request("POST", url),
                )
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}], "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2}},
                request=httpx.Request("POST", url),
            )

    monkeypatch.setattr(prov_mod.httpx, "Client", FakeClient)

    # Claude Opus 5.5 must omit temperature, set max_tokens=32000, and mark ephemeral cache_control
    opus = resolve_model_provider("google-cloud/claude-opus-5-5")
    opus.chat([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}], temperature=0.3, json_mode=True)
    opus_body = captured_payloads[-1]["json"]
    assert "temperature" not in opus_body
    assert opus_body["max_tokens"] == 32000
    assert opus_body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert opus_body["messages"][-1]["content"][0]["cache_control"] == {"type": "ephemeral"}

    # Gemini 4 must omit deprecated temperature & never send thinkingBudget
    gem = resolve_model_provider("google-cloud/gemini-4-hydrogen")
    gem.chat([{"role": "user", "content": "hello"}], temperature=0.2, json_mode=True)
    gem_body = captured_payloads[-1]["json"]
    assert "temperature" not in gem_body["generationConfig"]
    assert "thinkingBudget" not in gem_body["generationConfig"]
