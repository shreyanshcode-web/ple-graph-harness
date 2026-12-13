"""Live telemetry HTTP + MCP API feeding the Three.js 3D Simulation & Graph Studio."""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

from ..engineering.physics_sim import ENVIRONMENT_PRESETS, simulate_physics_steps
from ..engineering.sculta_engine import SCULTA_DISCIPLINE_TEMPLATES
from ..engineering.solvers import detect_3d_clashes
from ..security.sandbox import SecurityGuard


DEFAULT_SAMPLE_BIM_SCENE: Dict[str, Any] = {
    "scene_id": "ple-demo-mep-structural-bay",
    "title": "MEP Chilled-Water & Duct Routing vs Offset Structural Grid (PLE Benchmark Scenario)",
    "units": "meters",
    "grid": {"x_bays": [0.0, 6.0, 12.0, 18.0], "y_bays": [0.0, 6.0, 12.0], "levels": [0.0, 4.2]},
    "elements": [
        # Structural columns & steel wide-flange beams (W24x68 & W14x90)
        {"id": "COL-A1", "name": "Column W14x90 A1", "discipline": "structural", "category": "column", "min_xyz": [-0.2, 0.0, -0.2], "max_xyz": [0.2, 4.2, 0.2], "sheet": "S-101", "code_ref": "AISC 360"},
        {"id": "COL-B1", "name": "Column W14x90 B1", "discipline": "structural", "category": "column", "min_xyz": [5.8, 0.0, -0.2], "max_xyz": [6.2, 4.2, 0.2], "sheet": "S-101", "code_ref": "AISC 360"},
        {"id": "COL-A2", "name": "Column W14x90 A2", "discipline": "structural", "category": "column", "min_xyz": [-0.2, 0.0, 5.8], "max_xyz": [0.2, 4.2, 6.2], "sheet": "S-101", "code_ref": "AISC 360"},
        {"id": "COL-B2", "name": "Column W14x90 B2", "discipline": "structural", "category": "column", "min_xyz": [5.8, 0.0, 5.8], "max_xyz": [6.2, 4.2, 6.2], "sheet": "S-101", "code_ref": "AISC 360"},
        {"id": "BM-1", "name": "Girder W24x68 Grid-1", "discipline": "structural", "category": "beam", "min_xyz": [0.0, 3.35, -0.15], "max_xyz": [12.0, 3.95, 0.15], "sheet": "S-102", "code_ref": "AISC 360"},
        {"id": "BM-2", "name": "Girder W24x68 Grid-2 (Offset)", "discipline": "structural", "category": "beam", "min_xyz": [0.0, 3.35, 5.85], "max_xyz": [12.0, 3.95, 6.15], "sheet": "S-102", "code_ref": "AISC 360"},
        {"id": "BM-3", "name": "Infill Beam W18x40", "discipline": "structural", "category": "beam", "min_xyz": [5.88, 3.45, 0.0], "max_xyz": [6.12, 3.95, 6.0], "sheet": "S-102", "code_ref": "AISC 360"},
        {"id": "FTG-A1", "name": "Clay Spread Footing F1", "discipline": "civil", "category": "footing", "min_xyz": [-1.1, -0.7, -1.1], "max_xyz": [1.1, 0.0, 1.1], "sheet": "C-101", "code_ref": "ACI 318-19"},
        {"id": "FTG-B1", "name": "Clay Spread Footing F2", "discipline": "civil", "category": "footing", "min_xyz": [4.9, -0.7, -1.1], "max_xyz": [7.1, 0.0, 1.1], "sheet": "C-101", "code_ref": "ACI 318-19"},
        # HVAC supply air duct (initially routed slightly too high through BM-3 -> deliberate demo clash to visualize!)
        {"id": "DUCT-M1", "name": "Main Supply Duct 24x14", "discipline": "mechanical", "category": "duct", "min_xyz": [0.5, 3.25, 2.5], "max_xyz": [11.5, 3.60, 3.15], "sheet": "M-201", "code_ref": "ASHRAE 90.1"},
        # Chilled-water supply & return piping routed safely below girder soffit
        {"id": "CHW-S1", "name": "CHW Supply DN150 (6 in)", "discipline": "mechanical", "category": "chw_pipe", "min_xyz": [0.4, 2.95, 1.65], "max_xyz": [11.6, 3.12, 1.82], "sheet": "M-202", "code_ref": "ASHRAE 90.1"},
        {"id": "CHW-R1", "name": "CHW Return DN150 (6 in)", "discipline": "mechanical", "category": "chw_pipe", "min_xyz": [0.4, 2.95, 1.95], "max_xyz": [11.6, 3.12, 2.12], "sheet": "M-202", "code_ref": "ASHRAE 90.1"},
        # Sprinkler branch & heads (NFPA 13)
        {"id": "FP-MAIN", "name": "Sprinkler Main Header", "discipline": "fire_protection", "category": "sprinkler", "min_xyz": [1.2, 2.75, 4.1], "max_xyz": [10.8, 2.84, 4.19], "sheet": "FP-101", "code_ref": "NFPA 13"},
        {"id": "FP-H1", "name": "Sprinkler Head SH-01", "discipline": "fire_protection", "category": "sprinkler", "min_xyz": [2.4, 2.65, 4.08], "max_xyz": [2.52, 2.75, 4.20], "sheet": "FP-101", "code_ref": "NFPA 13"},
        {"id": "FP-H2", "name": "Sprinkler Head SH-02", "discipline": "fire_protection", "category": "sprinkler", "min_xyz": [5.4, 2.65, 4.08], "max_xyz": [5.52, 2.75, 4.20], "sheet": "FP-101", "code_ref": "NFPA 13"},
        {"id": "FP-H3", "name": "Sprinkler Head SH-03", "discipline": "fire_protection", "category": "sprinkler", "min_xyz": [8.4, 2.65, 4.08], "max_xyz": [8.52, 2.75, 4.20], "sheet": "FP-101", "code_ref": "NFPA 13"},
        # Electrical busway
        {"id": "EL-BUS1", "name": "480V Feeder Busway", "discipline": "electrical", "category": "panel", "min_xyz": [0.5, 3.05, 4.9], "max_xyz": [11.2, 3.22, 5.15], "sheet": "E-301", "code_ref": "NEC 210.19"},
    ],
}


class TelemetryStateStore:
    """Thread-safe shared state exposed to the Three.js 3D Simulation UI."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.session_id: str = "standby"
        self.model_api: str = "google-cloud/gemini-4-hydrogen"
        self.driver: str = "native"
        self.status: str = "idle"
        self.events: List[Dict[str, Any]] = []
        self.bim_scene: Dict[str, Any] = dict(DEFAULT_SAMPLE_BIM_SCENE)
        self.clash_report: Dict[str, Any] = detect_3d_clashes(self.bim_scene["elements"])
        self.cache_stats: Dict[str, Any] = {}
        self.usage: Dict[str, Any] = {}
        self.graph_snapshot: Dict[str, Any] = {"nodes": [], "edges": [], "stats": {}}
        self.audit_status: Dict[str, Any] = {"valid": True, "verified_count": 0}

    def update(self, **kwargs: Any) -> None:
        with self._lock:
            for k, v in kwargs.items():
                if hasattr(self, k):
                    setattr(self, k, v)
            if "bim_scene" in kwargs and isinstance(kwargs["bim_scene"], dict):
                els = kwargs["bim_scene"].get("elements") or []
                self.clash_report = detect_3d_clashes(els)

    def push_event(self, kind: str, message: str, data: Optional[Dict[str, Any]] = None) -> None:
        with self._lock:
            self.events.append({"kind": kind, "message": message, "data": data or {}})
            if len(self.events) > 200:
                self.events = self.events[-200:]

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "session_id": self.session_id,
                "model_api": self.model_api,
                "driver": self.driver,
                "status": self.status,
                "cache_stats": self.cache_stats,
                "usage": self.usage,
                "audit_status": self.audit_status,
                "clash_summary": {
                    "hard_clash_count": self.clash_report.get("hard_clash_count", 0),
                    "clearance_warning_count": self.clash_report.get("clearance_warning_count", 0),
                    "clash_free": self.clash_report.get("clash_free", True),
                },
                "events": self.events[-30:],
            }


def start_telemetry_server(
    *,
    host: str = "0.0.0.0",
    port: int = 8080,
    state_store: TelemetryStateStore,
    mcp_server: Any = None,
    sculta_runner: Any = None,
    cad_agent: Any = None,
    auth_token: Optional[str] = None,
) -> ThreadingHTTPServer:
    """Start non-blocking HTTP telemetry & MCP API server in a daemon thread."""

    _MIME_TYPES = {
        ".glb": "model/gltf-binary",
        ".svg": "image/svg+xml; charset=utf-8",
        ".png": "image/png",
        ".step": "application/step; charset=utf-8",
        ".sculta": "text/plain; charset=utf-8",
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-PLE-Token, X-Gemini-Api-Key")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, status: int, body: Any) -> None:
            raw = json.dumps(body, default=str).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw)

        def _authorized(self) -> bool:
            if not auth_token:
                return True
            presented = self.headers.get("X-PLE-Token", "")
            return SecurityGuard.constant_time_equals(presented, auth_token)

        def do_OPTIONS(self) -> None:
            self._send_json(HTTPStatus.NO_CONTENT, {})

        def do_GET(self) -> None:
            if not self._authorized():
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
                return
            if self.path == "/api/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "service": "ple-graph-harness"})
            elif self.path == "/api/gemini-agent":
                import os

                has_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "service": "ple-graph-harness-gemini-agent",
                        "server_key_configured": has_key,
                        "default_model": "gemini-4-hydrogen",
                    },
                )
            elif self.path == "/api/state":
                self._send_json(HTTPStatus.OK, state_store.snapshot())
            elif self.path == "/api/graph":
                with state_store._lock:
                    self._send_json(HTTPStatus.OK, state_store.graph_snapshot)
            elif self.path == "/api/scene3d":
                with state_store._lock:
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "scene": state_store.bim_scene,
                            "clash_report": state_store.clash_report,
                        },
                    )
            elif self.path == "/api/audit":
                with state_store._lock:
                    self._send_json(HTTPStatus.OK, state_store.audit_status)
            elif self.path == "/api/physics/presets":
                self._send_json(HTTPStatus.OK, ENVIRONMENT_PRESETS)
            elif self.path == "/api/sculta/templates":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "available": bool(sculta_runner and sculta_runner.is_available),
                        "version": sculta_runner.version() if sculta_runner else "unavailable",
                        "templates": SCULTA_DISCIPLINE_TEMPLATES,
                    },
                )
            elif self.path.startswith("/api/sculta/artifact/") and sculta_runner is not None:
                parts = self.path.split("?")[0].removeprefix("/api/sculta/artifact/").split("/")
                if len(parts) != 2:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid artifact path"})
                    return
                run_id, fname = parts[0], parts[1]
                try:
                    fpath = sculta_runner.resolve_artifact_path(run_id, fname)
                    ctype = _MIME_TYPES.get(fpath.suffix.lower(), "application/octet-stream")
                    self._send_bytes(HTTPStatus.OK, ctype, fpath.read_bytes())
                except FileNotFoundError:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Artifact not found"})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {self.path}"})

        def do_POST(self) -> None:
            if not self._authorized():
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Unauthorized"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(min(length, 4_000_000))
            try:
                payload = json.loads(raw_body.decode("utf-8") or "{}")
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return

            if self.path == "/api/clash-check":
                elements = payload.get("elements") or []
                min_clr = float(payload.get("min_clearance_m", 0.05))
                report = detect_3d_clashes(elements, min_clearance_m=min_clr)
                state_store.update(
                    bim_scene={
                        "scene_id": payload.get("scene_id", "custom-scene"),
                        "title": payload.get("title", "Interactive 3D Scene"),
                        "units": "meters",
                        "elements": elements,
                    }
                )
                self._send_json(HTTPStatus.OK, report)
                return

            if self.path == "/api/resolve-demo-clash":
                # Auto-reroute DUCT-M1 below BM-3 soffit (y: 3.00 -> 3.35) to demonstrate clash resolution
                with state_store._lock:
                    els = [dict(e) for e in state_store.bim_scene.get("elements", [])]
                for e in els:
                    if e.get("id") == "DUCT-M1":
                        e["min_xyz"] = [0.5, 3.00, 2.5]
                        e["max_xyz"] = [11.5, 3.35, 3.15]
                scene = dict(state_store.bim_scene)
                scene["elements"] = els
                state_store.update(bim_scene=scene)
                state_store.push_event("clash_resolved", "Rerouted DUCT-M1 below W18x40 infill beam soffit (clearance verified).")
                with state_store._lock:
                    self._send_json(HTTPStatus.OK, {"scene": state_store.bim_scene, "clash_report": state_store.clash_report})
                return

            if self.path == "/api/sculta/eval":
                if sculta_runner is None or not sculta_runner.is_available:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Sculta sandbox engine unavailable"})
                    return
                code = str(payload.get("code") or "")
                unit = str(payload.get("unit") or "m")
                strict = bool(payload.get("strict", True))
                critique = bool(payload.get("critique", True))
                try:
                    res = sculta_runner.eval_script(
                        code,
                        session_id=str(payload.get("session_id") or "studio"),
                        strict=strict,
                        critique=critique,
                        scene=True,
                        unit=unit,
                    )
                    out = res.to_dict()
                    out["urls"] = {
                        k: f"/api/sculta/artifact/{res.run_id}/{fname}"
                        for k, fname in res.artifacts.items()
                    }
                    state_store.push_event(
                        "sculta_eval",
                        f"Sculta {res.run_id}: ok={res.ok}, parts={res.diagnostics.get('part_count', 0)}",
                    )
                    with state_store._lock:
                        if res.clash_report:
                            state_store.clash_report = res.clash_report
                    self._send_json(HTTPStatus.OK, out)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if self.path == "/api/physics/simulate":
                elements = payload.get("elements") or []
                env_name = str(payload.get("environment") or "earth")
                steps = int(payload.get("steps") or 120)
                solver_profile = str(payload.get("solver_profile") or "unreal_chaos")
                overrides = payload.get("env_overrides")
                try:
                    sim_res = simulate_physics_steps(
                        elements,
                        environment=env_name,
                        steps=steps,
                        solver_profile=solver_profile,
                        env_overrides=overrides,
                    )
                    self._send_json(HTTPStatus.OK, sim_res)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if self.path == "/api/gemini-agent":
                if cad_agent is None:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "ScultaBuilderAgent unavailable"})
                    return
                prompt = str(payload.get("prompt") or "").strip()
                if not prompt:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "prompt is required"})
                    return
                header_key = (self.headers.get("X-Gemini-Api-Key") or "").strip() or None
                try:
                    res = cad_agent.build_and_simulate(
                        prompt=prompt,
                        discipline=str(payload.get("discipline") or "mechanical"),
                        existing_objects=payload.get("objects") or [],
                        mode=str(payload.get("mode") or "append"),
                        environment=str(payload.get("environment") or "earth"),
                        solver_profile=str(payload.get("solver_profile") or "unreal_chaos"),
                        env_overrides=payload.get("env_overrides"),
                        model_override=str(payload.get("model") or "").strip() or None,
                        api_key_override=header_key,
                        max_turns=int(payload.get("max_turns") or 7),
                        session_id=str(payload.get("session_id") or "studio-gemini-agent"),
                    )
                    state_store.push_event(
                        "gemini_agent_solve",
                        f"Gemini 3D Agent: {res.get('agent_message', '')[:120]}",
                    )
                    with state_store._lock:
                        if res.get("clash_report"):
                            state_store.clash_report = res["clash_report"]
                        if res.get("objects"):
                            state_store.bim_scene = {
                                "scene_id": "studio-gemini-agent",
                                "title": f"Autonomous Gemini 3D Sandbox ({payload.get('discipline', 'mechanical')})",
                                "units": "meters",
                                "elements": res["objects"],
                            }
                    self._send_json(HTTPStatus.OK, res)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": SecurityGuard.redact_secrets(str(exc))})
                return

            if self.path == "/api/sculta/agent":
                if cad_agent is None:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "ScultaBuilderAgent unavailable"})
                    return
                prompt = str(payload.get("prompt") or "").strip()
                if not prompt:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "prompt is required"})
                    return
                try:
                    res = cad_agent.build_objects(
                        prompt=prompt,
                        discipline=str(payload.get("discipline") or "mechanical"),
                        existing_objects=payload.get("objects") or [],
                        mode=str(payload.get("mode") or "append"),
                        session_id=str(payload.get("session_id") or "studio-agent"),
                    )
                    state_store.push_event(
                        "cad_agent_create",
                        f"AI 3D Builder: {res.get('agent_message', '')[:120]}",
                    )
                    with state_store._lock:
                        if res.get("clash_report"):
                            state_store.clash_report = res["clash_report"]
                        if res.get("objects"):
                            state_store.bim_scene = {
                                "scene_id": "studio-agent",
                                "title": f"AI 3D Sandbox ({payload.get('discipline', 'mechanical')})",
                                "units": "meters",
                                "elements": res["objects"],
                            }
                    self._send_json(HTTPStatus.OK, res)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if self.path == "/api/mcp" and mcp_server is not None:
                resp = mcp_server.handle_rpc(payload)
                self._send_json(HTTPStatus.OK, resp or {"ok": True})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {self.path}"})

    server = ThreadingHTTPServer((host, port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server
