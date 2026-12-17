"""Official PLE Protocol v1 WebSocket server (`serve.py`) binding to 0.0.0.0:$PORT."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import signal
import uuid
from typing import Any, Dict, Optional

import websockets
from websockets.asyncio.server import ServerConnection

from ple_harness.agent import PLEEngineeringAgent, PLEHarnessRuntime, TaskBridge
from ple_harness.config import HarnessConfig
from ple_harness.security.sandbox import SecurityGuard
from ple_harness.telemetry.api import start_telemetry_server


MAX_FRAME_BYTES = 15 * 1024 * 1024  # Safely under PLE 16 MiB frame limit


class WebSocketTaskBridge(TaskBridge):
    """Implements PLE docs/protocol.md v1 two-way JSON requests over WebSocket."""

    def __init__(self, ws: ServerConnection) -> None:
        self.ws = ws
        self._send_lock = asyncio.Lock()
        self._pending: Dict[str, asyncio.Future[Dict[str, Any]]] = {}

    def resolve_result(self, frame: Dict[str, Any]) -> None:
        req_id = str(frame.get("id") or "")
        fut = self._pending.pop(req_id, None)
        if fut is not None and not fut.done():
            fut.set_result(frame)

    def fail_all_pending(self, reason: str) -> None:
        for req_id, fut in list(self._pending.items()):
            if not fut.done():
                fut.set_result({"type": "result", "id": req_id, "ok": False, "error": reason})
            self._pending.pop(req_id, None)

    async def send_frame(self, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload, default=str)
        if len(raw.encode("utf-8")) > MAX_FRAME_BYTES:
            raise ValueError("Outbound WebSocket frame exceeds safe size limit")
        async with self._send_lock:
            await self.ws.send(raw)

    async def _request(self, req_type: str, payload: Dict[str, Any], timeout_sec: float = 130.0) -> Dict[str, Any]:
        req_id = uuid.uuid4().hex[:12]
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Dict[str, Any]] = loop.create_future()
        self._pending[req_id] = fut

        frame = {"type": req_type, "id": req_id, **payload}
        await self.send_frame(frame)
        try:
            return await asyncio.wait_for(fut, timeout=timeout_sec)
        except asyncio.TimeoutError:
            self._pending.pop(req_id, None)
            return {"type": "result", "id": req_id, "ok": False, "timed_out": True, "error": "Request timed out"}

    async def exec_cmd(self, command: str, timeout_sec: int = 120) -> Dict[str, Any]:
        resp = await self._request(
            "exec",
            {"command": command, "timeout_sec": timeout_sec},
            timeout_sec=float(timeout_sec) + 15.0,
        )
        return {
            "exit_code": int(resp.get("exit_code", -1 if not resp.get("ok", True) else 0)),
            "output": SecurityGuard.redact_secrets(str(resp.get("output") or "")),
            "truncated": bool(resp.get("truncated", False)),
            "timed_out": bool(resp.get("timed_out", False)),
        }

    async def read_file(self, path: str) -> Dict[str, Any]:
        resp = await self._request("read_file", {"path": path}, timeout_sec=60.0)
        if not resp.get("ok"):
            return {"ok": False, "error": resp.get("error", "read_file failed")}
        b64 = resp.get("content_b64") or ""
        raw = base64.b64decode(b64) if b64 else b""
        return {
            "ok": True,
            "bytes": raw,
            "size": int(resp.get("size", len(raw))),
            "truncated": bool(resp.get("truncated", False)),
        }

    async def write_file(self, path: str, content: str, *, append: bool = False) -> Dict[str, Any]:
        raw = content.encode("utf-8")
        # Stay well below 10 MB write_file and 16 MiB WebSocket frame caps via chunked appends.
        chunk_bytes = 6_000_000
        if len(raw) <= chunk_bytes:
            b64 = base64.b64encode(raw).decode("ascii")
            resp = await self._request(
                "write_file",
                {"path": path, "content_b64": b64, "append": append},
                timeout_sec=60.0,
            )
            return {
                "ok": bool(resp.get("ok", False)),
                "size": int(resp.get("size", len(raw))),
                "error": resp.get("error"),
            }

        total_written = 0
        for idx, offset in enumerate(range(0, len(raw), chunk_bytes)):
            part = raw[offset : offset + chunk_bytes]
            b64 = base64.b64encode(part).decode("ascii")
            resp = await self._request(
                "write_file",
                {"path": path, "content_b64": b64, "append": append or (idx > 0)},
                timeout_sec=60.0,
            )
            if not resp.get("ok"):
                return {
                    "ok": False,
                    "size": total_written,
                    "error": resp.get("error", f"chunk {idx} write failed"),
                }
            total_written += len(part)
        return {"ok": True, "size": total_written, "error": None}

    async def http_call(
        self,
        method: str,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        body: str = "",
    ) -> Dict[str, Any]:
        b64 = base64.b64encode(body.encode("utf-8")).decode("ascii") if body else ""
        resp = await self._request(
            "http",
            {
                "method": method,
                "url": url,
                "headers": headers or {},
                "body_b64": b64,
            },
            timeout_sec=60.0,
        )
        out_b64 = resp.get("body_b64") or ""
        out_text = base64.b64decode(out_b64).decode("utf-8", errors="replace") if out_b64 else ""
        return {
            "ok": bool(resp.get("ok", False)),
            "status": int(resp.get("status", 0)),
            "headers": resp.get("headers") or {},
            "body": out_text,
        }

    async def emit_log(self, message: str) -> None:
        await self.send_frame({"type": "log", "text": SecurityGuard.redact_secrets(message)})


async def handle_ws_connection(ws: ServerConnection, runtime: PLEHarnessRuntime) -> None:
    """Handle one PLE task session over WebSocket (Protocol v1)."""
    bridge = WebSocketTaskBridge(ws)
    cancel_event = asyncio.Event()

    try:
        raw_init = await asyncio.wait_for(ws.recv(), timeout=30.0)
        init_msg = json.loads(raw_init)
    except Exception as exc:
        await bridge.send_frame({"type": "error", "message": f"Invalid initial task frame: {exc}"})
        return

    if init_msg.get("type") != "task":
        await bridge.send_frame({"type": "error", "message": "First frame must have type='task'"})
        return

    session_id = str(init_msg.get("session") or uuid.uuid4().hex[:12])
    instruction = str(init_msg.get("instruction") or "")
    workdir = str(init_msg.get("workdir") or "/app")
    mcp_servers = init_msg.get("mcp_servers") or []
    limits = init_msg.get("limits") or {}
    agent_timeout_sec = float(limits.get("agent_timeout_sec") or 21600.0)

    agent = PLEEngineeringAgent(runtime, session_id=session_id)

    async def _reader_loop() -> None:
        async for raw in ws:
            try:
                frame = json.loads(raw)
            except json.JSONDecodeError:
                continue
            ftype = frame.get("type")
            if ftype == "result":
                bridge.resolve_result(frame)
            elif ftype == "cancel":
                cancel_event.set()
                bridge.fail_all_pending(str(frame.get("reason") or "cancelled"))
                break

    reader_task = asyncio.create_task(_reader_loop())
    try:
        result = await agent.solve(
            instruction=instruction,
            workdir=workdir,
            bridge=bridge,
            mcp_servers=mcp_servers,
            cancel_event=cancel_event,
            agent_timeout_sec=agent_timeout_sec,
        )
        usage_raw = result.get("usage") or {}
        await bridge.send_frame(
            {
                "type": "usage",
                "model": str(usage_raw.get("model") or runtime.config.model_api),
                "input_tokens": max(0, int(usage_raw.get("input_tokens", usage_raw.get("prompt_tokens", 0)) or 0)),
                "output_tokens": max(0, int(usage_raw.get("output_tokens", usage_raw.get("completion_tokens", 0)) or 0)),
                "cache_read_tokens": max(0, int(usage_raw.get("cache_read_tokens", 0) or 0)),
            }
        )
        await bridge.send_frame(
            {
                "type": "done",
                "final_message": SecurityGuard.redact_secrets(str(result.get("final_message") or "Completed.")),
            }
        )
    except Exception as exc:
        await bridge.send_frame(
            {
                "type": "error",
                "message": SecurityGuard.redact_secrets(f"Harness execution error: {exc}"),
            }
        )
    finally:
        reader_task.cancel()
        try:
            await reader_task
        except asyncio.CancelledError:
            pass


def build_seeded_telemetry_agent(runtime: PLEHarnessRuntime) -> PLEEngineeringAgent:
    """Create and seed the Graph Memory + CAD telemetry agent shared by serve.py and render_server.py."""
    agent = PLEEngineeringAgent(runtime, session_id="standby_v2")
    if agent.graph.statistics()["superseded_edges"] == 0:
        agent.updater.record_observation(
            action_type="INGEST_FILE",
            source_ref="Sheet_M201_RevA.md",
            content=(
                "Sheet M-201 specifies Main Supply Duct 24x14 and chilled_water_flow = 120 GPM "
                "per ASHRAE 90.1. Sheet S-102 defines W18x40 infill beam soffit at +3.45m."
            ),
        )
        agent.updater.record_observation(
            action_type="REVISION_UPDATE",
            source_ref="Addendum_2_RevB.md",
            content=(
                "Revision B supersedes Rev A: chilled_water_flow = 145 GPM on Sheet M-201; "
                "Main Supply Duct 24x14 rerouted below W18x40 beam per AISC 360 and NFPA 13."
            ),
        )
        agent.updater.flush_now()
        runtime.audit.record(
            session_id="standby",
            event_type="telemetry_demo_seeded",
            payload={"graph_stats": agent.graph.statistics()},
        )
    agent._sync_telemetry([])
    return agent


async def serve_forever() -> None:
    cfg = HarnessConfig.from_submission_yaml()
    runtime = PLEHarnessRuntime(cfg)

    if cfg.enable_telemetry_server:
        # Expose telemetry & MCP HTTP endpoint only when explicitly enabled (Docker/dev UI)
        dummy_agent = build_seeded_telemetry_agent(runtime)
        start_telemetry_server(
            host="0.0.0.0",
            port=cfg.telemetry_port,
            state_store=runtime.telemetry,
            mcp_server=dummy_agent.mcp_server,
            sculta_runner=runtime.sculta,
            cad_agent=dummy_agent.cad_agent,
            vector_store=runtime.vector_store,
            api_cache=runtime.api_cache,
            graph=dummy_agent.graph,
            rl_policy=runtime.rl_policy,
            auth_token=cfg.telemetry_token,
        )

    port = int(os.environ.get("PORT", "8765"))
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    async with websockets.serve(
        lambda ws: handle_ws_connection(ws, runtime),
        host="0.0.0.0",
        port=port,
        max_size=16 * 1024 * 1024,
        ping_interval=None,
        ping_timeout=None,
    ):
        print(f"[PLE-Graph-Harness] WebSocket server listening on ws://0.0.0.0:{port} (model={cfg.model_api})", flush=True)
        await stop_event.wait()


if __name__ == "__main__":
    asyncio.run(serve_forever())
