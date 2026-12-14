"""MCP JSON-RPC 2.0 server & relay bridge making Graph Memory + Solvers usable by ANY AI agent."""

from __future__ import annotations

import json
import sys
from typing import Any, Callable, Dict, List, Optional

from ..engineering.cad_understanding import (
    deep_parse_dxf,
    deep_parse_ifc_step,
    deep_parse_obj,
    deep_parse_sculta_source,
    encode_cad_context_for_model,
)
from ..engineering.physics_sim import simulate_physics_steps
from ..engineering.sculta_engine import SCULTA_DISCIPLINE_TEMPLATES, ScultaSandboxRunner
from ..engineering.solvers import (
    check_cooling_tower_npv,
    check_diaphragm_and_shear_wall,
    check_footing_bearing_and_settlement,
    check_lv_cable_sizing_and_vdrop,
    check_spillway_hydraulics,
    convert_unit,
    design_civil_site_and_wetland_layout,
    design_roof_deck_and_joists,
    detect_3d_clashes,
    optimize_cooling_tower_plant_lcc,
    optimize_footing_dimensions,
    size_lv_switchboard_and_feeders,
)
from ..memory.graph_tools import GraphMemoryTools
from ..memory.updater import GraphMemoryUpdater
from ..security.audit import TamperEvidentAuditLedger


class PLEMemoryMCPServer:
    """Model Context Protocol (MCP) JSON-RPC 2.0 server exposing PLE Graph & Physics tools.

    Compatible with Claude Code, Gemini CLI / Antigravity, Codex, Cursor, Hermes, Pi,
    LangChain MCP adapters, and any MCP-compliant AI agent.
    """

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(
        self,
        *,
        graph_tools: GraphMemoryTools,
        updater: GraphMemoryUpdater,
        audit: TamperEvidentAuditLedger,
        sculta_runner: Optional[ScultaSandboxRunner] = None,
        cad_agent: Any = None,
        vector_store: Any = None,
        rl_policy: Any = None,
        session_id: str = "mcp-default",
    ) -> None:
        self.graph_tools = graph_tools
        self.updater = updater
        self.audit = audit
        self.sculta_runner = sculta_runner
        self.cad_agent = cad_agent
        self.vector_store = vector_store or getattr(graph_tools.graph, "vector_store", None)
        self.rl_policy = rl_policy
        self.session_id = session_id
        self._tool_handlers: Dict[str, Callable[[Dict[str, Any]], Any]] = {
            "graph_ingest_episode": self._tool_ingest,
            "graph_insight_forge": self._tool_insight_forge,
            "graph_panorama_search": self._tool_panorama,
            "graph_quick_search": self._tool_quick_search,
            "graph_dependency_trace": self._tool_dependency_trace,
            "vector_upsert": self._tool_vector_upsert,
            "vector_semantic_search": self._tool_vector_search,
            "model_memory_summary": self._tool_model_memory_summary,
            "cad_deep_inspect": self._tool_cad_deep_inspect,
            "rl_policy_optimize": self._tool_rl_policy_optimize,
            "clash_detect_3d": self._tool_clash_detect,
            "physics_simulate_3d": self._tool_physics_simulate,
            "sculta_eval_3d": self._tool_sculta_eval,
            "sculta_agent_create_3d": self._tool_sculta_agent_create,
            "sculta_templates": self._tool_sculta_templates,
            "unit_convert": self._tool_unit_convert,
            "footing_check": self._tool_footing_check,
            "footing_optimize": self._tool_footing_optimize,
            "diaphragm_shear_check": self._tool_diaphragm_check,
            "roof_deck_design": self._tool_roof_deck_design,
            "civil_site_layout": self._tool_civil_site_layout,
            "lv_switchboard_size": self._tool_lv_switchboard_size,
            "cooling_tower_lcc_optimize": self._tool_cooling_tower_lcc_optimize,
            "spillway_check": self._tool_spillway_check,
            "lv_cable_sizing_check": self._tool_lv_cable_check,
            "cooling_tower_npv": self._tool_cooling_npv,
            "audit_verify_chain": self._tool_audit_verify,
        }

    def tool_definitions(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "graph_ingest_episode",
                "description": "Ingest a drawing callout, specification excerpt, calculation, or revision into the encrypted bitemporal knowledge graph and per-model Vector DB.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "source_ref": {"type": "string"},
                        "content": {"type": "string"},
                        "action_type": {"type": "string", "default": "OBSERVATION"},
                        "discipline": {"type": "string"},
                        "model_api": {"type": "string"},
                    },
                    "required": ["source_ref", "content"],
                },
            },
            {
                "name": "graph_insight_forge",
                "description": "Multi-subquery deep retrieval across the engineering knowledge graph with dependency chains and superseded-revision warnings.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "task_requirement": {"type": "string", "default": ""},
                        "max_sub_queries": {"type": "integer", "default": 5},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "graph_panorama_search",
                "description": "Bitemporal search separating active specifications from superseded/expired revisions.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "include_expired": {"type": "boolean", "default": True},
                        "limit": {"type": "integer", "default": 25},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "graph_quick_search",
                "description": "Fast BM25 + TF-IDF hybrid search over active engineering facts and entities.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer", "default": 10},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "graph_dependency_trace",
                "description": "Trace multi-hop dependencies for an entity (sheet, structural member, code clause, parameter).",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "entity_name": {"type": "string"},
                        "max_hops": {"type": "integer", "default": 2},
                    },
                    "required": ["entity_name"],
                },
            },
            {
                "name": "clash_detect_3d",
                "description": "Detect 3D AABB hard clashes and minimum-clearance violations across structural & MEP components.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "elements": {"type": "array", "items": {"type": "object"}},
                        "min_clearance_m": {"type": "number", "default": 0.05},
                    },
                    "required": ["elements"],
                },
            },
            {
                "name": "unit_convert",
                "description": "Dimension-checked SI / US Customary engineering unit conversion.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "number"},
                        "from_unit": {"type": "string"},
                        "to_unit": {"type": "string"},
                    },
                    "required": ["value", "from_unit", "to_unit"],
                },
            },
            {
                "name": "footing_check",
                "description": "Check spread footing bearing pressure, safety factor, and 1D clay consolidation settlement.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "column_load_kn": {"type": "number"},
                        "width_m": {"type": "number"},
                        "length_m": {"type": "number"},
                        "allowable_bearing_kpa": {"type": "number"},
                        "clay_thickness_m": {"type": "number", "default": 0.0},
                        "cc": {"type": "number", "default": 0.0},
                        "e0": {"type": "number", "default": 1.0},
                        "sigma0_kpa": {"type": "number", "default": 100.0},
                    },
                    "required": ["column_load_kn", "width_m", "length_m", "allowable_bearing_kpa"],
                },
            },
            {
                "name": "cooling_tower_npv",
                "description": "Calculate 25-year HVAC cooling tower lifecycle Net Present Value (NPV) cost.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "capex_usd": {"type": "number"},
                        "annual_energy_usd": {"type": "number"},
                        "annual_water_maint_usd": {"type": "number"},
                        "discount_rate": {"type": "number", "default": 0.06},
                        "years": {"type": "integer", "default": 25},
                    },
                    "required": ["capex_usd", "annual_energy_usd", "annual_water_maint_usd"],
                },
            },
            {
                "name": "audit_verify_chain",
                "description": "Verify SHA-256 hash chain, HMAC-SHA256 signatures, and Merkle root of the execution audit ledger.",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "physics_simulate_3d",
                "description": "Simulate rigid-body gravity, seismic shake (ASCE 7), hydrostatic buoyancy, and aerodynamic wind drag at fixed 60Hz timesteps.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "elements": {"type": "array", "items": {"type": "object"}},
                        "environment": {"type": "string", "enum": ["earth", "seismic", "flood", "wind", "moon", "zero_g"], "default": "earth"},
                        "steps": {"type": "integer", "default": 120},
                    },
                    "required": ["elements"],
                },
            },
            {
                "name": "sculta_eval_3d",
                "description": "Compile and strictly verify watertight 3D CAD geometry using Sculta-Pipe DSL inside an isolated sandbox, exporting .glb/.step/.svg/.png and checking 3D clashes.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string"},
                        "strict": {"type": "boolean", "default": True},
                        "unit": {"type": "string", "default": "m"},
                    },
                    "required": ["code"],
                },
            },
            {
                "name": "sculta_agent_create_3d",
                "description": "Use the 3D CAD Co-Pilot Agent to create engineering objects from natural language inside Sculta + Blender sandbox and verify watertightness and 3D clashes.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string"},
                        "discipline": {"type": "string", "default": "mechanical"},
                        "mode": {"type": "string", "enum": ["append", "replace"], "default": "append"},
                        "existing_objects": {"type": "array", "items": {"type": "object"}},
                    },
                    "required": ["prompt"],
                },
            },
            {
                "name": "sculta_templates",
                "description": "Return starter Sculta-Pipe 3D CAD templates for Structural, Civil, Electrical, and Mechanical PLE disciplines.",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "vector_upsert",
                "description": "Store dense embedding vector + AEAD-encrypted engineering text in persistent SQLite WAL Vector DB partitioned by model_api.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "model_api": {"type": "string", "default": "global"},
                        "namespace": {"type": "string", "default": "episodes"},
                        "discipline": {"type": "string", "default": "general_engineering"},
                        "source_ref": {"type": "string", "default": "mcp"},
                    },
                    "required": ["text"],
                },
            },
            {
                "name": "vector_semantic_search",
                "description": "Cosine k-NN semantic search across encrypted Vector DB with Redis L1 result caching, filtered by model_api or cross-model.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "model_api": {"type": "string"},
                        "namespace": {"type": "string"},
                        "discipline": {"type": "string"},
                        "top_k": {"type": "integer", "default": 6},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "model_memory_summary",
                "description": "Summarize per-model Graph Memory edges/nodes and Vector DB embeddings stored across every model.",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "cad_deep_inspect",
                "description": "Parse and understand raw DXF, IFC4, STEP, OBJ, or Sculta-Pipe CAD sources into canonical BIM bounds, clash alerts, and Model Context Card.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "format": {"type": "string", "enum": ["dxf", "ifc", "step", "obj", "sculta"]},
                        "content": {"type": "string"},
                        "filename": {"type": "string", "default": "model"},
                    },
                    "required": ["format", "content"],
                },
            },
            {
                "name": "rl_policy_optimize",
                "description": "Evaluate and rank CAD actions/fixes using the GRPO reinforcement-learned policy + verifiable 3D clash & physics rewards.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "elements": {"type": "array", "items": {"type": "object"}},
                        "environment": {"type": "string", "default": "earth"},
                        "instruction": {"type": "string", "default": ""},
                    },
                    "required": ["elements"],
                },
            },
            {
                "name": "diaphragm_shear_check",
                "description": "Verify structural seismic/wind diaphragm shear, chord tension, shear-wall DCR, and steel beam flexure.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "length_m": {"type": "number"},
                        "width_m": {"type": "number"},
                        "tributary_weight_kn": {"type": "number"},
                        "seismic_cs": {"type": "number", "default": 0.18},
                        "wind_pressure_kpa": {"type": "number", "default": 1.2},
                    },
                    "required": ["length_m", "width_m", "tributary_weight_kn"],
                },
            },
            {
                "name": "footing_optimize",
                "description": "Optimize civil spread footing width for allowable bearing pressure and clay settlement limits.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "column_load_kn": {"type": "number"},
                        "allowable_bearing_kpa": {"type": "number"},
                        "max_settlement_mm": {"type": "number", "default": 25.0},
                    },
                    "required": ["column_load_kn", "allowable_bearing_kpa"],
                },
            },
            {
                "name": "spillway_check",
                "description": "Verify open-channel spillway capacity and freeboard via Manning equation.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "bottom_width_m": {"type": "number"},
                        "flow_depth_m": {"type": "number"},
                        "channel_depth_m": {"type": "number"},
                        "bed_slope": {"type": "number"},
                        "design_flow_m3_s": {"type": "number"},
                    },
                    "required": ["bottom_width_m", "flow_depth_m", "channel_depth_m", "bed_slope", "design_flow_m3_s"],
                },
            },
            {
                "name": "lv_cable_sizing_check",
                "description": "Size NEC 210.19/310.16 copper feeder cables with continuous ampacity and 3-phase voltage-drop limits.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "load_amps": {"type": "number"},
                        "length_m": {"type": "number"},
                        "voltage_v": {"type": "number", "default": 480.0},
                    },
                    "required": ["load_amps", "length_m"],
                },
            },
            {
                "name": "roof_deck_design",
                "description": "Design structural steel roof deck, SJI joists, ASCE 7 snow drift & lateral diaphragm shear.",
                "inputSchema": {"type": "object", "properties": {"roof_length_m": {"type": "number"}, "roof_width_m": {"type": "number"}, "ground_snow_pg_kpa": {"type": "number"}}},
            },
            {
                "name": "civil_site_layout",
                "description": "Optimize civil campus site layout with wetland buffer setback, cut/fill grading, utility routing, and IFC4 export.",
                "inputSchema": {"type": "object", "properties": {"site_width_m": {"type": "number"}, "site_depth_m": {"type": "number"}, "wetland_buffer_m": {"type": "number"}}},
            },
            {
                "name": "lv_switchboard_size",
                "description": "Size LV switchboard bus and all 32+ feeder/branch circuits for NEC continuous ampacity and <=3%/<=5% voltage drop.",
                "inputSchema": {"type": "object", "properties": {"circuits": {"type": "array", "items": {"type": "object"}}, "main_voltage_v": {"type": "number"}}},
            },
            {
                "name": "cooling_tower_lcc_optimize",
                "description": "Optimize cooling-tower heat-rejection plant for N+1 capacity, wet-bulb approach, energy/water OPEX & 25-yr LCC.",
                "inputSchema": {"type": "object", "properties": {"peak_heat_rejection_kw": {"type": "number"}, "horizon_years": {"type": "integer"}}},
            },
        ]

    def handle_rpc(self, request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process one JSON-RPC 2.0 MCP message and return response dict (or None for notifications)."""
        rpc_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "ple-graph-memory-mcp", "version": "0.1.0"},
                },
            }

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {"tools": self.tool_definitions()},
            }

        if method == "tools/call":
            tool_name = params.get("name", "")
            args = params.get("arguments") or {}
            handler = self._tool_handlers.get(tool_name)
            if handler is None:
                return {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "error": {"code": -32601, "message": f"Unknown MCP tool: {tool_name}"},
                }
            try:
                out = handler(args)
                self.audit.record(
                    session_id=self.session_id,
                    event_type=f"mcp_tool:{tool_name}",
                    payload={"args": args, "ok": True},
                )
                return {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(out, indent=2, default=str)}],
                        "structuredContent": out,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": rpc_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": f"Error executing {tool_name}: {exc}"}],
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self) -> None:
        """Run line-delimited JSON-RPC 2.0 MCP server over stdin/stdout."""
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
                sys.stdout.write(json.dumps(err) + "\n")
                sys.stdout.flush()
                continue
            resp = self.handle_rpc(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, default=str) + "\n")
                sys.stdout.flush()

    def _tool_ingest(self, args: Dict[str, Any]) -> Dict[str, Any]:
        ep_id = self.updater.record_observation(
            action_type=args.get("action_type", "OBSERVATION"),
            source_ref=args["source_ref"],
            content=args["content"],
            discipline=args.get("discipline"),
            model_api=args.get("model_api"),
        )
        flushed = self.updater.flush_now()
        return {"episode_id": ep_id, "flushed": flushed, "stats": self.updater.graph.statistics()}

    def _tool_vector_upsert(self, args: Dict[str, Any]) -> Dict[str, Any]:
        if self.vector_store is None:
            raise RuntimeError("EncryptedVectorStore is not initialized")
        return self.vector_store.upsert(
            str(args["text"]),
            model_api=str(args.get("model_api") or self.updater.default_model_api or "global"),
            namespace=str(args.get("namespace") or "episodes"),
            discipline=str(args.get("discipline") or "general_engineering"),
            source_ref=str(args.get("source_ref") or "mcp"),
        )

    def _tool_vector_search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        if self.vector_store is None:
            raise RuntimeError("EncryptedVectorStore is not initialized")
        return self.vector_store.search(
            str(args["query"]),
            model_api=args.get("model_api"),
            namespace=args.get("namespace"),
            discipline=args.get("discipline"),
            top_k=int(args.get("top_k") or 6),
        )

    def _tool_model_memory_summary(self, _args: Dict[str, Any]) -> Dict[str, Any]:
        return self.updater.graph.model_statistics()

    def _tool_cad_deep_inspect(self, args: Dict[str, Any]) -> Dict[str, Any]:
        fmt = str(args.get("format") or "ifc").lower().strip()
        content = str(args.get("content") or "")
        fname = str(args.get("filename") or f"upload.{fmt}")
        if fmt == "dxf":
            parsed = deep_parse_dxf(content, fname)
        elif fmt in ("ifc", "step", "stp"):
            parsed = deep_parse_ifc_step(content, fname)
        elif fmt == "obj":
            parsed = deep_parse_obj(content, fname)
        else:
            parsed = deep_parse_sculta_source(content, fname)
        els = parsed.get("bim_elements") or []
        card = encode_cad_context_for_model(
            bim_elements=els,
            clash_report=parsed.get("clash_report"),
            codes_detected=parsed.get("codes_detected"),
            units_detected=parsed.get("units_detected"),
        )
        return {**parsed, "model_context_card": card}

    def _tool_rl_policy_optimize(self, args: Dict[str, Any]) -> Dict[str, Any]:
        pol = self.rl_policy
        if pol is None and self.cad_agent is not None:
            pol = getattr(self.cad_agent, "rl_policy", None)
        if pol is None:
            raise RuntimeError("CADRLPolicyEngine is not initialized")
        return pol.recommend_action(
            bim_elements=args.get("elements") or [],
            instruction=str(args.get("instruction") or ""),
            environment=str(args.get("environment") or "earth"),
        )

    def _tool_insight_forge(self, args: Dict[str, Any]) -> Dict[str, Any]:
        res = self.graph_tools.insight_forge(
            args["query"],
            task_requirement=args.get("task_requirement", ""),
            max_sub_queries=int(args.get("max_sub_queries", 5)),
        )
        return res.to_dict()

    def _tool_panorama(self, args: Dict[str, Any]) -> Dict[str, Any]:
        res = self.graph_tools.panorama_search(
            args["query"],
            include_expired=bool(args.get("include_expired", True)),
            limit=int(args.get("limit", 25)),
        )
        return res.to_dict()

    def _tool_quick_search(self, args: Dict[str, Any]) -> Dict[str, Any]:
        res = self.graph_tools.quick_search(
            args["query"],
            limit=int(args.get("limit", 10)),
        )
        return res.to_dict()

    def _tool_dependency_trace(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self.graph_tools.dependency_trace(
            args["entity_name"],
            max_hops=int(args.get("max_hops", 2)),
        )

    def _tool_clash_detect(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return detect_3d_clashes(
            args["elements"],
            min_clearance_m=float(args.get("min_clearance_m", 0.05)),
        )

    def _tool_physics_simulate(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return simulate_physics_steps(
            args["elements"],
            environment=str(args.get("environment") or "earth"),
            steps=int(args.get("steps") or 120),
        )

    def _tool_unit_convert(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return convert_unit(
            float(args["value"]),
            str(args["from_unit"]),
            str(args["to_unit"]),
        )

    def _tool_footing_check(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return check_footing_bearing_and_settlement(
            column_load_kn=float(args["column_load_kn"]),
            width_m=float(args["width_m"]),
            length_m=float(args["length_m"]),
            allowable_bearing_kpa=float(args["allowable_bearing_kpa"]),
            clay_thickness_m=float(args.get("clay_thickness_m", 0.0)),
            cc=float(args.get("cc", 0.0)),
            e0=float(args.get("e0", 1.0)),
            sigma0_kpa=float(args.get("sigma0_kpa", 100.0)),
        )

    def _tool_footing_optimize(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return optimize_footing_dimensions(**{k: float(v) for k, v in args.items()})

    def _tool_diaphragm_check(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return check_diaphragm_and_shear_wall(**{k: float(v) for k, v in args.items()})

    def _tool_roof_deck_design(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return design_roof_deck_and_joists(**args)

    def _tool_civil_site_layout(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return design_civil_site_and_wetland_layout(**args)

    def _tool_lv_switchboard_size(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return size_lv_switchboard_and_feeders(**args)

    def _tool_cooling_tower_lcc_optimize(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return optimize_cooling_tower_plant_lcc(**args)

    def _tool_spillway_check(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return check_spillway_hydraulics(**{k: float(v) for k, v in args.items()})

    def _tool_lv_cable_check(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return check_lv_cable_sizing_and_vdrop(**args)

    def _tool_cooling_npv(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return check_cooling_tower_npv(
            capex_usd=float(args["capex_usd"]),
            annual_energy_usd=float(args["annual_energy_usd"]),
            annual_water_maint_usd=float(args["annual_water_maint_usd"]),
            discount_rate=float(args.get("discount_rate", 0.06)),
            years=int(args.get("years", 25)),
        )

    def _tool_audit_verify(self, _args: Dict[str, Any]) -> Dict[str, Any]:
        return self.audit.verify_chain()

    def _tool_sculta_eval(self, args: Dict[str, Any]) -> Dict[str, Any]:
        if self.sculta_runner is None:
            raise RuntimeError("ScultaSandboxRunner is not initialized")
        res = self.sculta_runner.eval_script(
            str(args["code"]),
            session_id=self.session_id,
            strict=bool(args.get("strict", True)),
            unit=str(args.get("unit", "m")),
        )
        return res.to_dict()

    def _tool_sculta_agent_create(self, args: Dict[str, Any]) -> Dict[str, Any]:
        if self.cad_agent is None:
            raise RuntimeError("ScultaBuilderAgent is not initialized")
        return self.cad_agent.build_objects(
            prompt=str(args["prompt"]),
            discipline=str(args.get("discipline") or "mechanical"),
            existing_objects=args.get("existing_objects") or [],
            mode=str(args.get("mode") or "append"),
            session_id=self.session_id,
        )

    def _tool_sculta_templates(self, _args: Dict[str, Any]) -> Dict[str, Any]:
        return SCULTA_DISCIPLINE_TEMPLATES
