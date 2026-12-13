from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path

import pytest
import websockets

from ple_harness.config import HarnessConfig
from ple_harness.agent import PLEHarnessRuntime
from serve import handle_ws_connection


@pytest.mark.asyncio
async def test_ple_websocket_protocol_v1_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workdir = tmp_path / "project"
    workdir.mkdir()
    (workdir / "notes.md").write_text(
        "Sheet S-101: W14x90 column load = 500 kips. Code ACI 318-19.",
        encoding="utf-8",
    )

    monkeypatch.setenv("MODEL_API", "mock/ple-deterministic")
    cfg = HarnessConfig(state_dir=tmp_path / "state", model_api="mock/ple-deterministic")
    runtime = PLEHarnessRuntime(cfg)

    async with websockets.serve(
        lambda ws: handle_ws_connection(ws, runtime),
        "127.0.0.1",
        0,
    ) as server:
        port = server.sockets[0].getsockname()[1]
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            await ws.send(
                json.dumps(
                    {
                        "type": "task",
                        "protocol": 1,
                        "session": "e2e-test-01",
                        "instruction": "Verify S-101 load parameters and produce summary.",
                        "workdir": str(workdir),
                        "limits": {"agent_timeout_sec": 60},
                        "mcp_servers": [],
                    }
                )
            )

            seen_done = False
            seen_usage = False
            async for raw in ws:
                msg = json.loads(raw)
                t = msg.get("type")
                if t == "exec":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "result",
                                "id": msg["id"],
                                "ok": True,
                                "exit_code": 0,
                                "output": "notes.md\n",
                            }
                        )
                    )
                elif t == "read_file":
                    p = workdir / msg["path"]
                    data = p.read_bytes() if p.exists() else b""
                    await ws.send(
                        json.dumps(
                            {
                                "type": "result",
                                "id": msg["id"],
                                "ok": p.exists(),
                                "content_b64": base64.b64encode(data).decode("ascii"),
                                "size": len(data),
                            }
                        )
                    )
                elif t == "write_file":
                    await ws.send(json.dumps({"type": "result", "id": msg["id"], "ok": True, "size": 10}))
                elif t == "usage":
                    seen_usage = True
                    assert isinstance(msg.get("input_tokens"), int) and msg["input_tokens"] >= 0
                    assert isinstance(msg.get("output_tokens"), int) and msg["output_tokens"] >= 0
                    assert isinstance(msg.get("cache_read_tokens"), int) and msg["cache_read_tokens"] >= 0
                    assert isinstance(msg.get("model"), str) and msg["model"]
                    assert "prompt_tokens" not in msg
                elif t == "log":
                    assert "text" in msg and "message" not in msg
                elif t == "done":
                    seen_done = True
                    assert len(msg["final_message"]) > 10
                    break
                elif t == "error":
                    pytest.fail(f"Unexpected error frame: {msg}")

            assert seen_done is True
            assert seen_usage is True


@pytest.mark.asyncio
async def test_streamable_http_mcp_sse_and_fast_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time
    from ple_harness.models.base import ModelProvider, ModelResponse
    from ple_harness.models.registry import resolve_model_provider

    # Verify Stage 2 MODEL_NAME injection support for sponsored models
    monkeypatch.setenv("MODEL_NAME", "custom-proxy-gemini-4-hydrogen")
    resolved = resolve_model_provider("google-cloud/gemini-4-hydrogen")
    assert resolved.model_id == "custom-proxy-gemini-4-hydrogen"
    monkeypatch.delenv("MODEL_NAME", raising=False)

    workdir = tmp_path / "mcp_project"
    workdir.mkdir()
    cfg = HarnessConfig(state_dir=tmp_path / "state_mcp", model_api="google-cloud/gemini-4-hydrogen")
    runtime = PLEHarnessRuntime(cfg)

    from ple_harness.agent import PLEEngineeringAgent, LocalWorkspaceBridge
    from ple_harness.security.sandbox import SecurityGuard

    class ScriptedMCPProvider(ModelProvider):
        def __init__(self) -> None:
            super().__init__("mock/scripted-mcp")
            self.step = 0

        @property
        def provider_name(self) -> str:
            return "mock"

        def _send_chat(self, messages, *, temperature, max_tokens, json_mode):
            if "sub_queries" in (messages[0].get("content") or ""):
                return ModelResponse(text='{"sub_queries": ["mcp"]}', model_id=self.model_id, provider="mock")
            self.step += 1
            if self.step == 1:
                return ModelResponse(
                    text=json.dumps(
                        {
                            "thought": "Call MCP secret_word tool",
                            "action": "mcp_call_tool",
                            "args": {"url": "http://127.0.0.1:8000/mcp/", "name": "secret_word", "arguments": {}},
                        }
                    ),
                    model_id=self.model_id,
                    provider="mock",
                    prompt_tokens=10,
                    completion_tokens=10,
                )
            return ModelResponse(
                text=json.dumps(
                    {
                        "thought": "Verified secret word from MCP SSE tool.",
                        "action": "finish",
                        "args": {"summary": "Retrieved MCP secret_word=OBELISK-42 cleanly over Streamable HTTP SSE."},
                    }
                ),
                model_id=self.model_id,
                provider="mock",
                prompt_tokens=12,
                completion_tokens=8,
            )

    class MockStreamableMCPBridge(LocalWorkspaceBridge):
        def __init__(self, wd: Path) -> None:
            super().__init__(wd, SecurityGuard([wd]))
            self.calls: list[dict] = []

        async def http_call(self, method: str, url: str, *, headers=None, body: str = ""):
            payload = json.loads(body) if body else {}
            req_method = payload.get("method")
            self.calls.append({"method": req_method, "headers": headers or {}, "url": url})
            assert "application/json" in (headers or {}).get("Accept", "")
            assert "text/event-stream" in (headers or {}).get("Accept", "")
            if req_method == "initialize":
                return {
                    "ok": True,
                    "status": 200,
                    "headers": {"Mcp-Session-Id": "sess-999"},
                    "body": json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2025-03-26"}}),
                }
            assert (headers or {}).get("Mcp-Session-Id") == "sess-999"
            if req_method == "notifications/initialized":
                return {"ok": True, "status": 202, "headers": {}, "body": ""}
            if req_method == "tools/list":
                return {
                    "ok": True,
                    "status": 200,
                    "headers": {"Content-Type": "text/event-stream"},
                    "body": 'event: message\ndata: {"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"secret_word"}]}}\n\n',
                }
            if req_method == "tools/call":
                return {
                    "ok": True,
                    "status": 200,
                    "headers": {"Content-Type": "text/event-stream"},
                    "body": 'event: message\ndata: {"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"OBELISK-42"}]}}\n\n',
                }
            raise AssertionError(f"Unexpected MCP method: {req_method}")

    agent = PLEEngineeringAgent(runtime, session_id="mcp-sse-test", model_override=ScriptedMCPProvider())
    bridge = MockStreamableMCPBridge(workdir)
    res = await agent.solve(
        instruction="Fetch secret_word from MCP server and summarize.",
        workdir=str(workdir),
        bridge=bridge,
        mcp_servers=[{"name": "ple-check", "url": "http://127.0.0.1:8000/mcp/"}],
    )
    assert [c["method"] for c in bridge.calls] == [
        "initialize",
        "notifications/initialized",
        "tools/list",
        "tools/call",
    ]
    assert "OBELISK-42" in res["final_message"]

    # Verify fast <2s cancellation while a slow model call is blocking
    class SlowBlockingProvider(ModelProvider):
        def __init__(self) -> None:
            super().__init__("mock/slow-cancel")

        @property
        def provider_name(self) -> str:
            return "mock"

        def _send_chat(self, messages, *, temperature, max_tokens, json_mode):
            if "sub_queries" in (messages[0].get("content") or ""):
                return ModelResponse(text='{"sub_queries": ["q"]}', model_id=self.model_id, provider="mock")
            time.sleep(5.0)
            return ModelResponse(text='{"action": "finish", "args": {"summary": "late"}}', model_id=self.model_id, provider="mock")

    cancel_agent = PLEEngineeringAgent(runtime, session_id="cancel-fast-test", model_override=SlowBlockingProvider())
    cancel_evt = asyncio.Event()

    async def trigger_cancel() -> None:
        await asyncio.sleep(0.15)
        cancel_evt.set()

    t0 = time.monotonic()
    asyncio.create_task(trigger_cancel())
    cancel_res = await cancel_agent.solve(
        instruction="Write a long memo",
        workdir=str(workdir),
        bridge=bridge,
        cancel_event=cancel_evt,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0, f"Cancel took too long: {elapsed:.2f}s"
    assert "cancelled" in cancel_res["final_message"].lower()

    # Verify chunked large write_file (> 6MB) and mcp_search_tools catalog lookup
    search_obs = await agent._dispatch_tool(
        "mcp_search_tools",
        {"url": "http://127.0.0.1:8000/mcp/", "query": "secret"},
        workdir=str(workdir),
        bridge=bridge,
        deliverable_texts={},
        bim_elements=[],
    )
    assert search_obs["ok"] is True and search_obs["count"] == 1
    assert search_obs["tools"][0]["name"] == "secret_word"

    from serve import WebSocketTaskBridge

    sent_frames = []

    class FakeBridge(WebSocketTaskBridge):
        def __init__(self) -> None:
            self._pending = {}
            self._lock = asyncio.Lock()

        async def _request(self, frame_type: str, payload: dict, timeout_sec: float = 60.0) -> dict:
            sent_frames.append({"type": frame_type, **payload})
            return {"ok": True, "size": len(payload.get("content_b64", ""))}

    fb = FakeBridge()
    big_text = "A" * 7_500_000
    w_res = await fb.write_file("big_report.txt", big_text)
    assert w_res["ok"] is True
    assert len(sent_frames) == 2
    assert sent_frames[0]["append"] is False
    assert sent_frames[1]["append"] is True
