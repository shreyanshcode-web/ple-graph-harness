"""Render Web Service HTTP entrypoint for PLE-Graph-Harness Telemetry, CAD, Physics & RL API.

Keeps `serve.py` purely compliant with the PLE Stage 2 WebSocket protocol while exposing the
HTTP REST / MCP / Sculta / Physics / CAD Understanding API cleanly on `0.0.0.0:$PORT` for Render.
"""

from __future__ import annotations

import os
import signal
import threading

from ple_harness.agent import PLEHarnessRuntime
from ple_harness.config import HarnessConfig
from ple_harness.telemetry.api import start_telemetry_server
from serve import build_seeded_telemetry_agent


def main() -> None:
    cfg = HarnessConfig.from_submission_yaml()
    runtime = PLEHarnessRuntime(cfg)
    seeded = build_seeded_telemetry_agent(runtime)
    port = int(os.environ.get("PORT", str(cfg.telemetry_port or 8080)))
    server = start_telemetry_server(
        host="0.0.0.0",
        port=port,
        state_store=runtime.telemetry,
        mcp_server=seeded.mcp_server,
        sculta_runner=runtime.sculta,
        cad_agent=seeded.cad_agent,
        vector_store=runtime.vector_store,
        api_cache=runtime.api_cache,
        graph=seeded.graph,
        rl_policy=runtime.rl_policy,
        auth_token=cfg.telemetry_token,
    )
    print(f"[PLE-Graph-Harness] Render HTTP API listening on http://0.0.0.0:{port}", flush=True)

    stop_event = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, lambda _s, _f: stop_event.set())
        except Exception:
            pass
    stop_event.wait()
    server.shutdown()
    server.server_close()


if __name__ == "__main__":
    main()
