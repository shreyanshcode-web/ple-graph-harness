"""Live telemetry HTTP + MCP API feeding the Three.js 3D Simulation & Graph Studio."""

from __future__ import annotations

import base64
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..engineering.cad_understanding import (
    deep_parse_blend,
    deep_parse_dae,
    deep_parse_dxf,
    deep_parse_fbx,
    deep_parse_glb,
    deep_parse_gltf_json,
    deep_parse_ifc_step,
    deep_parse_obj,
    deep_parse_sculta_source,
    deep_parse_stl,
    deep_parse_udatasmith,
    deep_parse_unreal_t3d,
    deep_parse_unreal_uasset,
    deep_parse_usd,
    encode_cad_context_for_model,
    export_scene_to_blender_py,
    export_scene_to_unreal_t3d,
)
from ..engineering.physics_sim import ENVIRONMENT_PRESETS, simulate_physics_steps
from ..engineering.sculta_engine import SCULTA_DISCIPLINE_TEMPLATES
from ..engineering.solvers import detect_3d_clashes, export_elements_to_ifc4
from ..rl import CADRLPolicyEngine, KAGGLE_PRETRAINED_MODELS, compute_cad_rl_reward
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
        self.api_cache_stats: Dict[str, Any] = {}
        self.model_memory: Dict[str, Any] = {}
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
                "api_cache_stats": self.api_cache_stats,
                "model_memory": self.model_memory,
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
    vector_store: Any = None,
    api_cache: Any = None,
    graph: Any = None,
    rl_policy: Any = None,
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

        def _send_bytes(
            self,
            status: int,
            content_type: str,
            data: bytes,
            extra_headers: Optional[Dict[str, str]] = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, X-PLE-Token, X-Gemini-Api-Key")
            self.send_header(
                "Access-Control-Expose-Headers",
                "X-PLE-Cache, X-PLE-Cache-Layer, X-PLE-Cache-Backend, X-PLE-Model",
            )
            if extra_headers:
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_json(
            self,
            status: int,
            body: Any,
            *,
            extra_headers: Optional[Dict[str, str]] = None,
        ) -> None:
            raw = json.dumps(body, default=str).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw, extra_headers=extra_headers)

        def _cached_post(
            self,
            route: str,
            payload: Dict[str, Any],
            compute_fn: Any,
            *,
            model_api: str = "global",
            bypass_cache: bool = False,
        ) -> tuple[Dict[str, Any], Dict[str, str]]:
            if api_cache is None:
                return compute_fn(), {"X-PLE-Cache": "BYPASS", "X-PLE-Model": model_api}
            out, meta = api_cache.execute_cached(
                route=route,
                payload=payload,
                compute_fn=compute_fn,
                model_api=model_api,
                bypass_cache=bypass_cache,
            )
            self._sync_telemetry_counters()
            hdrs = {
                "X-PLE-Cache": "HIT" if meta.get("hit") else "MISS",
                "X-PLE-Cache-Layer": str(meta.get("layer") or "compute"),
                "X-PLE-Cache-Backend": str(meta.get("backend") or "memory-lru"),
                "X-PLE-Model": str(meta.get("model_api") or model_api),
            }
            return out, hdrs

        def _sync_telemetry_counters(self) -> None:
            with state_store._lock:
                if api_cache is not None:
                    state_store.api_cache_stats = api_cache.stats_snapshot()
                if graph is not None:
                    state_store.model_memory = graph.model_statistics()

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
            if self.path in ("/", "/health", "/api/health"):
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "status": "ok",
                        "service": "ple-graph-harness",
                        "endpoints": [
                            "/health",
                            "/api/health",
                            "/api/state",
                            "/api/graph",
                            "/api/scene3d",
                            "/api/cad/understand",
                            "/api/cad/export",
                            "/api/physics/simulate",
                            "/api/rl/status",
                            "/api/mcp",
                        ],
                    },
                )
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
            elif self.path == "/api/vector/stats":
                if vector_store is None:
                    self._send_json(HTTPStatus.OK, {"total_vectors": 0, "models": {}})
                else:
                    self._send_json(HTTPStatus.OK, vector_store.model_statistics())
            elif self.path == "/api/models/memory":
                vec_stats = vector_store.model_statistics() if vector_store is not None else {"total_vectors": 0, "models": {}}
                graph_stats = graph.model_statistics() if graph is not None else {}
                cache_stats = api_cache.stats_snapshot() if api_cache is not None else state_store.cache_stats
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "graph": graph_stats,
                        "vector_db": vec_stats,
                        "redis_api_cache": cache_stats,
                    },
                )
            elif self.path == "/api/physics/presets":
                self._send_json(HTTPStatus.OK, ENVIRONMENT_PRESETS)
            elif self.path == "/api/rl/status":
                pol = rl_policy or (getattr(cad_agent, "rl_policy", None) if cad_agent is not None else None) or CADRLPolicyEngine()
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "policy": pol.training_metrics,
                        "kaggle_models": KAGGLE_PRETRAINED_MODELS,
                        "kaggle_dataset": "shreyanshsingh7777/ple-cad-rl-corpus",
                        "kaggle_kernel": "shreyanshsingh7777/ple-cad-grpo-reinforcement-learning-trainer",
                    },
                )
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
                report, hdrs = self._cached_post(
                    "clash_check",
                    {"elements": elements, "min_clearance_m": min_clr},
                    lambda: detect_3d_clashes(elements, min_clearance_m=min_clr),
                    bypass_cache=bool(payload.get("bypass_cache")),
                )
                state_store.update(
                    bim_scene={
                        "scene_id": payload.get("scene_id", "custom-scene"),
                        "title": payload.get("title", "Interactive 3D Scene"),
                        "units": "meters",
                        "elements": elements,
                    }
                )
                self._send_json(HTTPStatus.OK, report, extra_headers=hdrs)
                return

            if self.path == "/api/vector/ingest":
                if vector_store is None:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "Vector store unavailable"})
                    return
                text = str(payload.get("text") or "").strip()
                if not text:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "text is required"})
                    return
                model_id = str(payload.get("model_api") or state_store.model_api or "global")
                header_key = (self.headers.get("X-Gemini-Api-Key") or "").strip() or None
                res = vector_store.upsert(
                    text,
                    model_api=model_id,
                    namespace=str(payload.get("namespace") or "api_ingest"),
                    discipline=str(payload.get("discipline") or "general_engineering"),
                    source_ref=str(payload.get("source_ref") or "api"),
                    metadata=payload.get("metadata") if isinstance(payload.get("metadata"), dict) else None,
                    gemini_api_key=header_key,
                )
                if graph is not None:
                    from ..memory.models import EngineeringEpisode

                    graph.add_episode(
                        EngineeringEpisode(
                            episode_id=res["vector_id"],
                            discipline=str(payload.get("discipline") or "general_engineering"),
                            action_type="VECTOR_INGEST",
                            source_ref=str(payload.get("source_ref") or "api"),
                            content=text,
                            model_api=model_id,
                        )
                    )
                self._sync_telemetry_counters()
                self._send_json(HTTPStatus.OK, res)
                return

            if self.path == "/api/vector/search":
                if vector_store is None:
                    self._send_json(HTTPStatus.OK, {"query": payload.get("query", ""), "results": []})
                    return
                query = str(payload.get("query") or "").strip()
                model_id = payload.get("model_api")
                header_key = (self.headers.get("X-Gemini-Api-Key") or "").strip() or None
                res, hdrs = self._cached_post(
                    "vector_search",
                    {
                        "query": query,
                        "model_api": model_id or "",
                        "namespace": payload.get("namespace") or "",
                        "discipline": payload.get("discipline") or "",
                        "top_k": int(payload.get("top_k") or 8),
                    },
                    lambda: vector_store.search(
                        query,
                        model_api=model_id,
                        namespace=payload.get("namespace"),
                        discipline=payload.get("discipline"),
                        top_k=int(payload.get("top_k") or 8),
                        gemini_api_key=header_key,
                    ),
                    model_api=str(model_id or "all"),
                    bypass_cache=bool(payload.get("bypass_cache")),
                )
                self._send_json(HTTPStatus.OK, res, extra_headers=hdrs)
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
                model_req = str(payload.get("model_api") or state_store.model_api or "global").strip()
                header_key = (self.headers.get("X-Gemini-Api-Key") or "").strip() or None
                try:
                    def _run_sculta_eval() -> Dict[str, Any]:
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
                        if vector_store is not None and out.get("ok"):
                            vector_store.upsert(
                                f"Sculta eval {res.run_id}: parts={res.diagnostics.get('part_count', 0)}, unit={unit}\n{code[:600]}",
                                model_api=model_req,
                                namespace="sculta_evals",
                                discipline=str(payload.get("discipline") or "mechanical"),
                                source_ref=f"sculta:{res.run_id}",
                                gemini_api_key=header_key,
                            )
                        return out

                    out, hdrs = self._cached_post(
                        "sculta_eval",
                        {"code": code, "unit": unit, "strict": strict, "critique": critique},
                        _run_sculta_eval,
                        model_api=model_req,
                        bypass_cache=bool(payload.get("bypass_cache")),
                    )
                    state_store.push_event(
                        "sculta_eval",
                        f"Sculta {out.get('run_id', '')} ({hdrs.get('X-PLE-Cache', 'MISS')}): ok={out.get('ok')}",
                    )
                    with state_store._lock:
                        if out.get("clash_report"):
                            state_store.clash_report = out["clash_report"]
                    self._send_json(HTTPStatus.OK, out, extra_headers=hdrs)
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
                    sim_res, hdrs = self._cached_post(
                        "physics_simulate",
                        {
                            "elements": elements,
                            "environment": env_name,
                            "steps": steps,
                            "solver_profile": solver_profile,
                            "env_overrides": overrides,
                        },
                        lambda: simulate_physics_steps(
                            elements,
                            environment=env_name,
                            steps=steps,
                            solver_profile=solver_profile,
                            env_overrides=overrides,
                        ),
                        bypass_cache=bool(payload.get("bypass_cache")),
                    )
                    self._send_json(HTTPStatus.OK, sim_res, extra_headers=hdrs)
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
                model_req = str(payload.get("model") or state_store.model_api or "google-cloud/gemini-4-hydrogen").strip()
                try:
                    def _run_gemini_solve() -> Dict[str, Any]:
                        ans = cad_agent.build_and_simulate(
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
                        if vector_store is not None and ans.get("ok"):
                            vector_store.upsert(
                                f"Prompt: {prompt}\nResponse: {ans.get('agent_message', '')}\nObjects: {[o.get('name') for o in ans.get('added_objects', [])]}",
                                model_api=str(ans.get("model") or model_req),
                                namespace="agent_solutions",
                                discipline=str(payload.get("discipline") or "mechanical"),
                                source_ref="gemini-agent",
                                metadata={"overall_pass": ans.get("overall_pass"), "env": ans.get("environment")},
                                gemini_api_key=header_key,
                            )
                        return ans

                    res, hdrs = self._cached_post(
                        "gemini_agent",
                        {
                            "prompt": prompt,
                            "discipline": payload.get("discipline", "mechanical"),
                            "mode": payload.get("mode", "append"),
                            "environment": payload.get("environment", "earth"),
                            "solver_profile": payload.get("solver_profile", "unreal_chaos"),
                            "objects": payload.get("objects") or [],
                            "env_overrides": payload.get("env_overrides"),
                        },
                        _run_gemini_solve,
                        model_api=model_req,
                        bypass_cache=bool(payload.get("bypass_cache")),
                    )
                    state_store.push_event(
                        "gemini_agent_solve",
                        f"Gemini 3D Agent ({hdrs.get('X-PLE-Cache', 'MISS')}): {res.get('agent_message', '')[:120]}",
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
                    self._sync_telemetry_counters()
                    self._send_json(HTTPStatus.OK, res, extra_headers=hdrs)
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
                model_req = str(payload.get("model_api") or state_store.model_api or "global").strip()
                header_key = (self.headers.get("X-Gemini-Api-Key") or "").strip() or None
                try:
                    def _run_sculta_agent() -> Dict[str, Any]:
                        ans = cad_agent.build_objects(
                            prompt=prompt,
                            discipline=str(payload.get("discipline") or "mechanical"),
                            existing_objects=payload.get("objects") or [],
                            mode=str(payload.get("mode") or "append"),
                            session_id=str(payload.get("session_id") or "studio-agent"),
                        )
                        if vector_store is not None and ans.get("ok"):
                            vector_store.upsert(
                                f"CAD Builder: {prompt}\nResponse: {ans.get('agent_message', '')}\nObjects: {[o.get('name') for o in ans.get('added_objects', [])]}",
                                model_api=model_req,
                                namespace="sculta_objects",
                                discipline=str(payload.get("discipline") or "mechanical"),
                                source_ref="sculta-agent",
                                gemini_api_key=header_key,
                            )
                        return ans

                    res, hdrs = self._cached_post(
                        "sculta_agent",
                        {
                            "prompt": prompt,
                            "discipline": payload.get("discipline") or "mechanical",
                            "mode": payload.get("mode") or "append",
                            "objects": payload.get("objects") or [],
                        },
                        _run_sculta_agent,
                        model_api=model_req,
                        bypass_cache=bool(payload.get("bypass_cache")),
                    )
                    state_store.push_event(
                        "cad_agent_create",
                        f"AI 3D Builder ({hdrs.get('X-PLE-Cache', 'MISS')}): {res.get('agent_message', '')[:120]}",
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
                    self._sync_telemetry_counters()
                    self._send_json(HTTPStatus.OK, res, extra_headers=hdrs)
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if self.path == "/api/mcp" and mcp_server is not None:
                method = str(payload.get("method") or "")
                params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
                tool_name = str(params.get("name") or "")
                readonly_mcp_tools = {
                    "graph_insight_forge",
                    "graph_panorama_search",
                    "graph_quick_search",
                    "vector_semantic_search",
                    "clash_detect_3d",
                    "model_memory_summary",
                    "cad_deep_inspect",
                    "rl_policy_optimize",
                }
                if method == "tools/list" or (method == "tools/call" and tool_name in readonly_mcp_tools):
                    args_dict = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
                    model_req = str(args_dict.get("model_api") or state_store.model_api or "global")
                    resp, hdrs = self._cached_post(
                        "mcp_read",
                        {"method": method, "name": tool_name, "arguments": args_dict},
                        lambda: mcp_server.handle_rpc(payload) or {"ok": True},
                        model_api=model_req,
                        bypass_cache=bool(payload.get("bypass_cache")),
                    )
                    self._send_json(HTTPStatus.OK, resp, extra_headers=hdrs)
                else:
                    resp = mcp_server.handle_rpc(payload)
                    self._sync_telemetry_counters()
                    self._send_json(HTTPStatus.OK, resp or {"ok": True})
                return

            if self.path == "/api/cad/understand":
                fname = str(payload.get("filename") or "model.ifc")
                ext = Path(fname).suffix.lower().lstrip(".") or str(payload.get("format") or "ifc").lower()
                raw_b64 = payload.get("content_b64")
                raw_bytes = base64.b64decode(raw_b64) if isinstance(raw_b64, str) and raw_b64 else str(payload.get("content") or "").encode("utf-8")
                text_str = raw_bytes.decode("utf-8", errors="replace")
                env_name = str(payload.get("environment") or "earth")
                pol = rl_policy or (getattr(cad_agent, "rl_policy", None) if cad_agent is not None else None) or CADRLPolicyEngine()
                model_req = str(payload.get("model_api") or state_store.model_api or "google-cloud/gemini-4-hydrogen")

                def _analyze_cad() -> Dict[str, Any]:
                    if ext == "dxf":
                        parsed = deep_parse_dxf(text_str, fname)
                    elif ext in ("ifc", "step", "stp"):
                        parsed = deep_parse_ifc_step(text_str, fname)
                    elif ext == "stl":
                        parsed = deep_parse_stl(raw_bytes, fname)
                    elif ext == "obj":
                        parsed = deep_parse_obj(text_str, fname)
                    elif ext == "glb":
                        parsed = deep_parse_glb(raw_bytes, fname)
                    elif ext == "gltf":
                        parsed = deep_parse_gltf_json(text_str, fname)
                    elif ext == "blend":
                        parsed = deep_parse_blend(raw_bytes, fname)
                    elif ext == "fbx":
                        parsed = deep_parse_fbx(raw_bytes, fname)
                    elif ext == "dae":
                        parsed = deep_parse_dae(text_str, fname)
                    elif ext == "t3d":
                        parsed = deep_parse_unreal_t3d(text_str, fname)
                    elif ext == "udatasmith":
                        parsed = deep_parse_udatasmith(text_str, fname)
                    elif ext in ("usd", "usda", "usdc"):
                        parsed = deep_parse_usd(raw_bytes, fname)
                    elif ext in ("uasset", "umap"):
                        parsed = deep_parse_unreal_uasset(raw_bytes, fname)
                    elif ext == "sculta":
                        parsed = deep_parse_sculta_source(text_str, fname)
                    else:
                        try:
                            jobj = json.loads(text_str)
                            els = jobj.get("elements", []) if isinstance(jobj, dict) else (jobj if isinstance(jobj, list) else [])
                            parsed = {"source": fname, "format": ext, "bim_elements": els}
                        except Exception:
                            parsed = {"source": fname, "format": ext, "bim_elements": [], "raw_preview": text_str[:2000]}

                    els = parsed.get("bim_elements") or []
                    clashes = detect_3d_clashes(els) if els else {"clash_free": True, "hard_clash_count": 0, "hard_clashes": []}
                    card = encode_cad_context_for_model(
                        bim_elements=els,
                        clash_report=clashes,
                        codes_detected=parsed.get("codes_detected"),
                        units_detected=parsed.get("units_detected"),
                    )
                    rl_rec = pol.recommend_action(
                        bim_elements=els,
                        clash_report=clashes,
                        file_kinds=[ext],
                        units_detected=parsed.get("units_detected"),
                        codes_detected=parsed.get("codes_detected"),
                        instruction=str(payload.get("prompt") or card[:400]),
                        environment=env_name,
                        top_n=4,
                    )
                    if vector_store is not None:
                        vector_store.upsert(
                            f"CAD Parse {fname} ({ext}): {card[:900]}",
                            model_api=model_req,
                            namespace="cad_understanding",
                            discipline=els[0].get("discipline", "structural") if els else "mechanical",
                            source_ref=fname,
                        )
                    return {
                        "ok": True,
                        "parsed": parsed,
                        "bim_elements": els,
                        "clash_report": clashes,
                        "model_context_card": card,
                        "rl_recommendation": rl_rec,
                    }

                out, hdrs = self._cached_post(
                    "cad_understand",
                    {"filename": fname, "format": ext, "len": len(raw_bytes), "head": text_str[:300], "environment": env_name},
                    _analyze_cad,
                    model_api=model_req,
                    bypass_cache=bool(payload.get("bypass_cache")),
                )
                if out.get("bim_elements"):
                    state_store.update(
                        bim_scene={
                            "scene_id": f"cad-{fname}",
                            "title": f"Uploaded CAD: {fname}",
                            "units": "meters",
                            "elements": out["bim_elements"],
                        }
                    )
                self._send_json(HTTPStatus.OK, out, extra_headers=hdrs)
                return

            if self.path == "/api/rl/recommend":
                pol = rl_policy or (getattr(cad_agent, "rl_policy", None) if cad_agent is not None else None) or CADRLPolicyEngine()
                els = payload.get("elements") or []
                env_name = str(payload.get("environment") or "earth")
                instr = str(payload.get("prompt") or payload.get("instruction") or "")
                model_req = str(payload.get("model_api") or state_store.model_api or "global")
                res, hdrs = self._cached_post(
                    "rl_recommend",
                    {"elements": els, "environment": env_name, "instruction": instr, "apply": bool(payload.get("apply"))},
                    lambda: {
                        "ok": True,
                        **pol.recommend_action(
                            bim_elements=els,
                            instruction=instr,
                            environment=env_name,
                            top_n=int(payload.get("top_n") or 4),
                        ),
                        "baseline_reward": compute_cad_rl_reward(candidate_objects=els, environment=env_name, prompt=instr),
                    },
                    model_api=model_req,
                    bypass_cache=bool(payload.get("bypass_cache")),
                )
                self._send_json(HTTPStatus.OK, res, extra_headers=hdrs)
                return

            if self.path == "/api/cad/export":
                fmt = str(payload.get("format") or "t3d").lower().lstrip(".")
                els = payload.get("elements") or []
                title = str(payload.get("title") or "PLE_Engineered_Scene")
                if fmt in ("py", "blender"):
                    out_txt = export_scene_to_blender_py(els, title=title)
                    fname = "ple_scene_blender.py"
                elif fmt in ("t3d", "unreal"):
                    out_txt = export_scene_to_unreal_t3d(els, title=title)
                    fname = "ple_scene_unreal.t3d"
                else:
                    out_txt = export_elements_to_ifc4(els, project_name=title)
                    fname = "ple_scene_model.ifc"
                self._send_json(HTTPStatus.OK, {"ok": True, "format": fmt, "filename": fname, "content": out_txt})
                return

            if self.path == "/api/rl/train":
                pol = rl_policy or (getattr(cad_agent, "rl_policy", None) if cad_agent is not None else None) or CADRLPolicyEngine()
                metrics = pol.train_grpo(
                    corpus_count=int(payload.get("corpus_count") or 150),
                    epochs=int(payload.get("epochs") or 48),
                    group_size=int(payload.get("group_size") or 4),
                    lr=float(payload.get("lr") or 0.14),
                )
                ckpt = pol.save_checkpoint()
                self._send_json(HTTPStatus.OK, {"ok": True, "metrics": metrics, "checkpoint": str(ckpt)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {self.path}"})

    server = ThreadingHTTPServer((host, port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server
