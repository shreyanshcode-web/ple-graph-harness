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
                elif t == "done":
                    seen_done = True
                    assert len(msg["final_message"]) > 10
                    break
                elif t == "error":
                    pytest.fail(f"Unexpected error frame: {msg}")

            assert seen_done is True
