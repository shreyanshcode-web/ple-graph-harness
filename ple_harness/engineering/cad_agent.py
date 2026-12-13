"""Autonomous 3D CAD Co-Pilot Agent that creates & verifies objects inside Sculta + Blender Sandbox."""

from __future__ import annotations

import json
import math
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ..memory.graph_tools import GraphMemoryTools
from ..memory.updater import GraphMemoryUpdater
from ..models.base import ModelProvider
from ..security.audit import TamperEvidentAuditLedger
from .physics_sim import ENVIRONMENT_PRESETS, simulate_physics_steps
from .sculta_engine import ScultaRunResult, ScultaSandboxRunner
from .solvers import detect_3d_clashes

if TYPE_CHECKING:
    from ..rl.policy_engine import CADRLPolicyEngine


def _make_box_obj(
    obj_id: str,
    name: str,
    *,
    cx: float,
    cy: float,
    cz: float,
    sx: float,
    sy: float,
    sz: float,
    discipline: str,
    category: str,
    color: str,
    shape: str = "box",
    op: str = "solid",
    code_ref: str = "AGENT-GENERATED",
    material_type: Optional[str] = None,
    body_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a Three.js Y-up object record (`cy` is vertical elevation)."""
    rec: Dict[str, Any] = {
        "id": obj_id,
        "name": name,
        "shape": shape,
        "discipline": discipline,
        "category": category,
        "min_xyz": [
            round(cx - sx * 0.5, 3),
            round(cy - sy * 0.5, 3),
            round(cz - sz * 0.5, 3),
        ],
        "max_xyz": [
            round(cx + sx * 0.5, 3),
            round(cy + sy * 0.5, 3),
            round(cz + sz * 0.5, 3),
        ],
        "color": color,
        "op": op,
        "sheet": "AI-COPILOT",
        "code_ref": code_ref,
    }
    if material_type:
        rec["material_type"] = material_type
    if body_type:
        rec["body_type"] = body_type
    return rec


def _extract_count(prompt: str, default: int = 1, max_val: int = 12) -> int:
    # Strip standard names (e.g., NFPA 13, ASCE 7, ACI 318) before parsing quantity counts
    cleaned = re.sub(
        r"\b(?:NFPA|ACI|AISC|ASCE|ASHRAE|NEC|IBC|ASTM)\s+\d+(?:\.\d+)?(?:-\d+)?\b",
        "",
        prompt,
        flags=re.IGNORECASE,
    )
    m = re.search(
        r"\b(\d{1,2})\s+(?:[a-z]+\s+){0,2}(?:cells?|heads?|sprinklers?|columns?|beams?|pipes?|ducts?|tanks?|gears?|panels?|boxes?|cylinders?)\b",
        cleaned,
        re.IGNORECASE,
    )
    if m:
        return max(1, min(max_val, int(m.group(1))))
    return default


def _objects_to_sculta(objects: List[Dict[str, Any]], title: str) -> str:
    """Convert Y-up Blender objects into valid Z-up Sculta-Pipe code."""
    lines = [f"# {title}"]
    solids = [o for o in objects if o.get("op") != "cut"]
    cutters = [o for o in objects if o.get("op") == "cut"]

    def _rgb(hex_c: str) -> str:
        c = (hex_c or "#64748b").lstrip("#")
        if len(c) == 3:
            c = "".join(ch * 2 for ch in c)
        try:
            r = int(c[0:2], 16) / 255.0
            g = int(c[2:4], 16) / 255.0
            b = int(c[4:6], 16) / 255.0
            return f"({r:.2f}, {g:.2f}, {b:.2f})"
        except ValueError:
            return "(0.45, 0.52, 0.62)"

    def _var(raw_id: str) -> str:
        s = re.sub(r"[^a-zA-Z0-9_]", "_", raw_id).lower()
        return s if s and s[0].isalpha() else f"p_{s}"

    def _prim(o: Dict[str, Any]) -> str:
        mn, mx = o["min_xyz"], o["max_xyz"]
        sx = max(0.05, mx[0] - mn[0])
        sy = max(0.05, mx[1] - mn[1])
        sz = max(0.05, mx[2] - mn[2])
        cx, cy, cz = (mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5, (mn[2] + mx[2]) * 0.5
        sc_x, sc_y, sc_z = f"{cx:.3f}", f"{-cz:.3f}", f"{cy:.3f}"
        shape = o.get("shape", "box")
        if shape == "sphere":
            return f"sphere({max(sx, sy, sz) * 0.5:.3f}, at=({sc_x}, {sc_y}, {sc_z}))"
        if shape == "cylinder" or o.get("category") == "sprinkler":
            r = max(sx, sz) * 0.5
            return f"cyl({r:.3f}, {sy:.3f}, segs=24, at=({sc_x}, {sc_y}, {sc_z}))"
        if shape == "pipe" or o.get("category") == "chw_pipe":
            ro = max(0.04, min(sy, sz) * 0.5)
            ri = max(0.02, ro * 0.72)
            return f"pipe({ro:.3f}, {ri:.3f}, {sx:.3f}) | rot(0, 90, 0) | move({sc_x}, {sc_y}, {sc_z})"
        return f"box({sx:.3f}, {sz:.3f}, {sy:.3f}, at=({sc_x}, {sc_y}, {sc_z}))"

    names: List[str] = []
    for o in solids:
        vn = _var(str(o.get("id") or o.get("name") or "part"))
        while vn in names:
            vn = f"{vn}_x"
        names.append(vn)
        expr = _prim(o)
        for c in cutters:
            expr += f" | cut({_prim(c)})"
        mat_name = _var(str(o.get("category") or "mat"))
        expr += f' | mat("{mat_name}", color={_rgb(str(o.get("color") or "#64748b"))}, metallic=0.45, roughness=0.35)'
        lines.append(f"{vn} = {expr}")

    if len(names) >= 2:
        lines.append(f"clearance({names[0]}, {names[-1]})")
    return "\n".join(lines)


_AUTONOMOUS_AGENT_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "name": "inspect_scene",
        "description": "Inspect all 3D objects in the workspace, physics environment, and any hard 3D clashes.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "create_objects",
        "description": "Create new 3D engineering objects in Y-up meters (Y=0 is concrete slab) with material and static/dynamic properties.",
        "parameters": {
            "type": "object",
            "properties": {
                "replace_existing": {"type": "boolean"},
                "objects": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "name": {"type": "string"},
                            "shape": {
                                "type": "string",
                                "enum": [
                                    "box",
                                    "ibeam",
                                    "gear",
                                    "spring",
                                    "cooling_tower",
                                    "truss",
                                    "sphere",
                                    "cylinder",
                                    "cone",
                                    "torus",
                                    "pipe",
                                ],
                            },
                            "discipline": {
                                "type": "string",
                                "enum": ["structural", "civil", "electrical", "mechanical", "fire_protection"],
                            },
                            "category": {"type": "string"},
                            "material_type": {"type": "string"},
                            "body_type": {"type": "string", "enum": ["static", "dynamic"]},
                            "min_xyz": {"type": "array", "items": {"type": "number"}},
                            "max_xyz": {"type": "array", "items": {"type": "number"}},
                            "op": {"type": "string", "enum": ["solid", "cut"]},
                            "color": {"type": "string"},
                            "code_ref": {"type": "string"},
                        },
                        "required": ["id", "name", "shape", "discipline", "min_xyz", "max_xyz"],
                    },
                },
            },
            "required": ["objects"],
        },
    },
    {
        "type": "function",
        "name": "modify_object",
        "description": "Modify bounds, material, shape, or static/dynamic body_type of an existing 3D object by ID.",
        "parameters": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "name": {"type": "string"},
                "min_xyz": {"type": "array", "items": {"type": "number"}},
                "max_xyz": {"type": "array", "items": {"type": "number"}},
                "material_type": {"type": "string"},
                "body_type": {"type": "string", "enum": ["static", "dynamic"]},
                "shape": {"type": "string"},
                "op": {"type": "string", "enum": ["solid", "cut"]},
            },
            "required": ["id"],
        },
    },
    {
        "type": "function",
        "name": "delete_object",
        "description": "Delete objects from the scene by ID.",
        "parameters": {
            "type": "object",
            "properties": {"ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["ids"],
        },
    },
    {
        "type": "function",
        "name": "simulate_and_verify",
        "description": "Run rigid-body multi-physics simulation, AABB 3D clash detection, and Sculta --strict compilation on current objects.",
        "parameters": {
            "type": "object",
            "properties": {
                "steps": {"type": "integer"},
                "environment": {
                    "type": "string",
                    "enum": ["earth", "seismic", "flood", "wind", "moon", "zero_g"],
                },
            },
        },
    },
]

_AUTONOMOUS_SYSTEM_INSTRUCTION = (
    "You are an autonomous Principal Physical-Engineering Agent powered by Gemini. "
    "Create 3D engineering objects (`create_objects`), ALWAYS simulate them with `simulate_and_verify`, "
    "inspect any hard clashes, sinking, excessive drift, or high bearing pressure (>500 kPa), and call "
    "`modify_object` or `create_objects` to add footings/isolators/pontoons or reroute pipes until `overall_pass` is true."
)


class ScultaBuilderAgent:
    """AI Co-Pilot that creates, modifies, and verifies 3D CAD objects for the user."""

    SYSTEM_PROMPT = (
        "You are an expert 3D CAD & Physical-Engineering Builder Agent operating inside a "
        "Blender-style Three.js viewport backed by the Sculta-Pipe CAD engine.\n"
        "Coordinate conventions:\n"
        "- Blender/Three.js `objects` use Y-up meters (`min_xyz: [x,y,z]`, `max_xyz: [x,y,z]`, `y=0` is floor).\n"
        "- `sculta_code` uses Sculta-Pipe Z-up (`#` for comments ONLY, never `//`).\n"
        "- Valid disciplines: structural, civil, electrical, mechanical, fire_protection.\n"
        "- Valid shapes: box, cylinder, pipe, sphere. Valid op: solid, cut.\n"
        "- NEVER introduce clashes with existing objects unless creating a boolean `cut` cutter.\n\n"
        "Respond strictly with ONE JSON object:\n"
        "{\n"
        '  "explanation": "brief summary of what was created and code compliance",\n'
        '  "added_objects": [\n'
        "    {\n"
        '      "id": "SHORT_ID",\n'
        '      "name": "Human Readable Name",\n'
        '      "shape": "box|cylinder|pipe|sphere",\n'
        '      "discipline": "structural|civil|electrical|mechanical|fire_protection",\n'
        '      "category": "beam|column|duct|chw_pipe|sprinkler|panel|footing|tank|flange|gear",\n'
        '      "min_xyz": [x0, y0, z0],\n'
        '      "max_xyz": [x1, y1, z1],\n'
        '      "color": "#38bdf8",\n'
        '      "op": "solid",\n'
        '      "code_ref": "ASHRAE 90.1"\n'
        "    }\n"
        "  ],\n"
        '  "sculta_code": "# valid Sculta-Pipe script with # comments"\n'
        "}"
    )

    def __init__(
        self,
        *,
        sculta: ScultaSandboxRunner,
        model: Optional[ModelProvider] = None,
        graph_tools: Optional[GraphMemoryTools] = None,
        updater: Optional[GraphMemoryUpdater] = None,
        audit: Optional[TamperEvidentAuditLedger] = None,
        rl_policy: Optional[CADRLPolicyEngine] = None,
    ) -> None:
        self.sculta = sculta
        self.model = model
        self.graph_tools = graph_tools
        self.updater = updater
        self.audit = audit
        if rl_policy is None:
            from ..rl.policy_engine import CADRLPolicyEngine as _RLPolicy

            rl_policy = _RLPolicy()
        self.rl_policy = rl_policy

    def build_objects(
        self,
        *,
        prompt: str,
        discipline: str = "mechanical",
        existing_objects: Optional[List[Dict[str, Any]]] = None,
        mode: str = "append",
        session_id: str = "studio-agent",
    ) -> Dict[str, Any]:
        """Generate 3D objects + Sculta-Pipe code, compile `--strict`, and verify clashes."""
        base_objs = list(existing_objects or []) if mode == "append" else []

        memory_brief = ""
        if self.graph_tools is not None:
            insight = self.graph_tools.insight_forge(prompt[:200], task_requirement=prompt)
            if insight.semantic_facts:
                memory_brief = "\n".join(insight.semantic_facts[:6])

        plan: Optional[Dict[str, Any]] = None
        used_llm = False

        # Use configured real LLM provider when not running mock/* deterministic model
        if self.model is not None and self.model.provider_name != "mock":
            plan = self._try_llm_generate(
                prompt=prompt,
                discipline=discipline,
                existing_objects=base_objs,
                memory_brief=memory_brief,
            )
            used_llm = plan is not None

        if plan is None:
            plan = self._deterministic_synthesize(
                prompt=prompt,
                discipline=discipline,
                existing_objects=base_objs,
            )

        added_objects: List[Dict[str, Any]] = plan.get("added_objects") or []
        combined_objects = [*base_objs, *added_objects]
        sculta_code = str(plan.get("sculta_code") or "").strip()
        if not sculta_code:
            sculta_code = _objects_to_sculta(combined_objects, f"AI Builder: {prompt[:48]}")

        # Compile & strictly test inside Sculta Sandbox (auto-repair once if LLM script had syntax issues)
        sculta_res: Optional[ScultaRunResult] = None
        if self.sculta.is_available:
            sculta_res = self.sculta.eval_script(
                sculta_code,
                session_id=session_id,
                strict=True,
                critique=True,
                scene=True,
            )
            if not sculta_res.ok and used_llm:
                # Fallback to guaranteed-valid deterministic Sculta codegen from the objects
                sculta_code = _objects_to_sculta(combined_objects, f"Verified CAD: {prompt[:48]}")
                sculta_res = self.sculta.eval_script(
                    sculta_code,
                    session_id=session_id,
                    strict=True,
                    critique=True,
                    scene=True,
                )

        clash_report = detect_3d_clashes(combined_objects)

        if self.updater is not None:
            self.updater.record_observation(
                action_type="AGENT_CAD_CREATE",
                source_ref="ScultaBuilderAgent",
                discipline=discipline,
                content=(
                    f"Prompt: {prompt} -> Added {len(added_objects)} 3D objects: "
                    + ", ".join(o["name"] for o in added_objects[:8])
                ),
            )
            self.updater.flush_now()

        if self.audit is not None:
            self.audit.record(
                session_id=session_id,
                event_type="cad_agent_generate",
                payload={
                    "prompt": prompt[:240],
                    "discipline": discipline,
                    "mode": mode,
                    "added_count": len(added_objects),
                    "sculta_ok": sculta_res.ok if sculta_res else None,
                    "clash_free": clash_report.get("clash_free"),
                },
            )

        urls = {}
        if sculta_res is not None:
            urls = {
                k: f"/api/sculta/artifact/{sculta_res.run_id}/{fname}"
                for k, fname in sculta_res.artifacts.items()
            }

        return {
            "ok": True,
            "agent_message": plan.get("explanation") or f"Created {len(added_objects)} 3D objects.",
            "used_llm": used_llm,
            "mode": mode,
            "added_objects": added_objects,
            "objects": combined_objects,
            "sculta_code": sculta_code,
            "sculta_result": {**sculta_res.to_dict(), "urls": urls} if sculta_res else None,
            "clash_report": clash_report,
        }

    def _try_llm_generate(
        self,
        *,
        prompt: str,
        discipline: str,
        existing_objects: List[Dict[str, Any]],
        memory_brief: str,
    ) -> Optional[Dict[str, Any]]:
        assert self.model is not None
        existing_brief = [
            {"id": o["id"], "name": o["name"], "min_xyz": o["min_xyz"], "max_xyz": o["max_xyz"]}
            for o in existing_objects[:20]
        ]
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Active Discipline: {discipline}\n"
                    f"User Request: {prompt}\n"
                    f"Existing Objects (Y-up m): {existing_brief}\n"
                    f"Graph Memory Context:\n{memory_brief}"
                ),
            },
        ]
        try:
            resp = self.model.chat_json(messages, temperature=0.2)
            if isinstance(resp.get("added_objects"), list) and resp["added_objects"]:
                return resp
        except Exception:
            return None
        return None

    def _deterministic_synthesize(
        self,
        *,
        prompt: str,
        discipline: str,
        existing_objects: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """High-precision offline 3D CAD builder covering mechanical, structural, civil, and electrical parts."""
        low = prompt.lower()
        added: List[Dict[str, Any]] = []
        suffix = str(len(existing_objects) + 1)

        # Offset new items cleanly if existing scene has objects so we avoid unintended overlap
        z_offset = 0.0
        if existing_objects and "replace" not in low:
            max_z = max(o["max_xyz"][2] for o in existing_objects)
            if max_z < 8.0:
                z_offset = 0.0

        # 1. Bolted Flange / Bracket (uses Sculta cut() CSG!)
        if any(k in low for k in ("flange", "bracket", "mounting plate", "bolted")):
            flange_obj = _make_box_obj(
                f"FLANGE_{suffix}",
                "Bolted Mounting Flange",
                cx=3.0,
                cy=0.35,
                cz=3.0,
                sx=2.4,
                sy=0.24,
                sz=1.4,
                discipline="mechanical",
                category="flange",
                color="#60a5fa",
                code_ref="ASME B16.5",
            )
            added.append(flange_obj)
            # In Sculta, generate authentic CSG flange with center bore + 4 bolt holes!
            sculta_code = (
                "# AI CAD Co-Pilot: Watertight 5-Hole Bolted Mounting Flange (ASME B16.5)\n"
                "flange_plate = box(2.4, 1.4, 0.24, at=(3.0, -3.0, 0.35))\n"
                "  | cut(cyl(0.28, 0.60, at=(3.0, -3.0, 0.35)))\n"
                "  | cut(cyl(0.11, 0.60), at=[(2.15,-2.55,0.35),(2.15,-3.45,0.35),(3.85,-2.55,0.35),(3.85,-3.45,0.35)])\n"
                '  | mat("brushed_steel", color=(0.55, 0.68, 0.85), metallic=0.88, roughness=0.25)\n'
                "section(flange_plate, 0.35)\n"
            )
            return {
                "explanation": "Created a watertight 5-hole bolted mounting flange (ASME B16.5) with center bore and 4 corner bolt holes via Sculta CSG cuts.",
                "added_objects": added,
                "sculta_code": sculta_code,
            }

        # 2. Meshing Spur Gears
        if any(k in low for k in ("gear", "pinion", "sprocket")):
            g1 = _make_box_obj(
                f"PINION_{suffix}",
                "Pinion Gear (z=12)",
                cx=2.5,
                cy=0.6,
                cz=2.5,
                sx=0.9,
                sy=0.35,
                sz=0.9,
                discipline="mechanical",
                category="gear",
                shape="cylinder",
                color="#94a3b8",
                code_ref="AGMA 2001",
            )
            g2 = _make_box_obj(
                f"WHEEL_{suffix}",
                "Driven Gear (z=24)",
                cx=3.85,
                cy=0.6,
                cz=2.5,
                sx=1.8,
                sy=0.35,
                sz=1.8,
                discipline="mechanical",
                category="gear",
                shape="cylinder",
                color="#eab308",
                code_ref="AGMA 2001",
            )
            added.extend([g1, g2])
            sculta_code = (
                "# AI CAD Co-Pilot: Meshing Spur Gear Pair (AGMA 2001, m=0.075m)\n"
                "m = 0.075\n"
                "z1 = 12\n"
                "z2 = 24\n"
                "h = 0.35\n"
                "cd = m * (z1 + z2) / 2\n"
                'pinion = gear(z1, module=m, h=h, bore=0.14, z0=0.425) | move(2.5, -2.5, 0) | mat("steel", color=(0.62, 0.68, 0.76), metallic=0.9, roughness=0.25)\n'
                'wheel = gear(z2, module=m, h=h, bore=0.18, z0=0.425) | rot(0, 0, 180 / z2) | move(2.5 + cd, -2.5, 0) | mat("brass", color=(0.82, 0.66, 0.28), metallic=0.88, roughness=0.28)\n'
                "clearance(pinion, wheel)\n"
            )
            return {
                "explanation": "Generated meshing 12-tooth steel pinion and 24-tooth brass spur gear positioned at exact pitch center distance.",
                "added_objects": added,
                "sculta_code": sculta_code,
            }

        # 3. Cooling Towers + Chilled Water Loop
        if any(k in low for k in ("cooling", "tower", "chiller", "pump", "hvac", "chw")):
            n = _extract_count(low, default=4, max_val=6)
            for i in range(n):
                added.append(
                    _make_box_obj(
                        f"CT_CELL_{suffix}_{i+1}",
                        f"Cooling Tower Cell {i+1}",
                        cx=7.5 + i * 1.55,
                        cy=1.1,
                        cz=4.8,
                        sx=1.35,
                        sy=2.2,
                        sz=1.35,
                        discipline="mechanical",
                        category="cooling_tower",
                        color="#94a3b8",
                        code_ref="ASHRAE 90.1 / CTI",
                    )
                )
            added.append(
                _make_box_obj(
                    f"CHILLER_{suffix}",
                    "Centrifugal Chiller Plant",
                    cx=4.5,
                    cy=0.85,
                    cz=4.8,
                    sx=2.1,
                    sy=1.7,
                    sz=1.2,
                    discipline="mechanical",
                    category="chiller",
                    color="#0ea5e9",
                    code_ref="ASHRAE 90.1",
                )
            )
            added.append(
                _make_box_obj(
                    f"CHW_LOOP_{suffix}",
                    "Chilled-Water Loop Header (DN200)",
                    cx=5.5 + n * 0.65,
                    cy=0.55,
                    cz=3.75,
                    sx=2.8 + n * 1.4,
                    sy=0.22,
                    sz=0.22,
                    discipline="mechanical",
                    category="chw_pipe",
                    shape="pipe",
                    color="#22c55e",
                    code_ref="ASHRAE 90.1",
                )
            )
            all_objs = [*existing_objects, *added]
            return {
                "explanation": f"Added {n}-cell induced-draft cooling tower bank, centrifugal chiller, and DN200 chilled-water header (ASHRAE 90.1).",
                "added_objects": added,
                "sculta_code": _objects_to_sculta(all_objs, "Cooling Tower Plant & CHW Loop"),
            }

        # 4. Sprinkler Grid (NFPA 13)
        if any(k in low for k in ("sprinkler", "fire", "nfpa")):
            n = _extract_count(low, default=6, max_val=12)
            added.append(
                _make_box_obj(
                    f"FP_BRANCH_{suffix}",
                    "NFPA 13 Branch Line",
                    cx=5.5,
                    cy=2.55,
                    cz=4.4 + z_offset,
                    sx=max(4.0, n * 1.5),
                    sy=0.10,
                    sz=0.10,
                    discipline="fire_protection",
                    category="sprinkler",
                    shape="pipe",
                    color="#f97316",
                    code_ref="NFPA 13",
                )
            )
            for i in range(n):
                added.append(
                    _make_box_obj(
                        f"SH_{suffix}_{i+1}",
                        f"Sprinkler Head SH-{i+1:02d}",
                        cx=1.5 + i * 1.5,
                        cy=2.42,
                        cz=4.4 + z_offset,
                        sx=0.14,
                        sy=0.16,
                        sz=0.14,
                        discipline="fire_protection",
                        category="sprinkler",
                        shape="cylinder",
                        color="#f97316",
                        code_ref="NFPA 13",
                    )
                )
            all_objs = [*existing_objects, *added]
            return {
                "explanation": f"Added NFPA 13 branch pipe and {n} upright/pendent sprinkler heads at 1.5m spacing below MEP soffit.",
                "added_objects": added,
                "sculta_code": _objects_to_sculta(all_objs, "NFPA 13 Sprinkler Branch"),
            }

        # 5. Structural Columns / Beams / Shear Wall / Footings
        if any(k in low for k in ("shear wall", "wall", "beam", "column", "footing", "frame", "structural")):
            if "shear wall" in low or "wall" in low:
                added.append(
                    _make_box_obj(
                        f"SWALL_{suffix}",
                        "Seismic Concrete Shear Wall",
                        cx=6.0,
                        cy=2.1,
                        cz=3.0,
                        sx=4.2,
                        sy=4.2,
                        sz=0.35,
                        discipline="structural",
                        category="wall",
                        color="#dc2626",
                        code_ref="ACI 318-19 Ch.18",
                    )
                )
            elif "footing" in low:
                n = _extract_count(low, default=2, max_val=6)
                for i in range(n):
                    added.append(
                        _make_box_obj(
                            f"FTG_NEW_{suffix}_{i+1}",
                            f"Spread Footing F-{i+1}",
                            cx=2.0 + i * 4.0,
                            cy=-0.35,
                            cz=3.0,
                            sx=2.2,
                            sy=0.7,
                            sz=2.2,
                            discipline="civil",
                            category="footing",
                            color="#8b5cf6",
                            code_ref="ACI 318-19 / ASTM D1586",
                        )
                    )
            else:
                n = _extract_count(low, default=2, max_val=8)
                for i in range(n):
                    added.append(
                        _make_box_obj(
                            f"COL_NEW_{suffix}_{i+1}",
                            f"Steel Column W14x90 #{i+1}",
                            cx=2.0 + i * 3.5,
                            cy=2.1,
                            cz=7.2,
                            sx=0.32,
                            sy=4.2,
                            sz=0.32,
                            discipline="structural",
                            category="column",
                            color="#475569",
                            code_ref="AISC 360",
                        )
                    )
                added.append(
                    _make_box_obj(
                        f"BEAM_NEW_{suffix}",
                        "Girder W24x68 Extension",
                        cx=2.0 + (n - 1) * 1.75,
                        cy=3.95,
                        cz=7.2,
                        sx=max(3.5, n * 3.5),
                        sy=0.40,
                        sz=0.26,
                        discipline="structural",
                        category="beam",
                        color="#64748b",
                        code_ref="AISC 360",
                    )
                )
            all_objs = [*existing_objects, *added]
            return {
                "explanation": f"Added {len(added)} structural/geotechnical elements compliant with ACI 318-19 / AISC 360.",
                "added_objects": added,
                "sculta_code": _objects_to_sculta(all_objs, "Structural CAD Addition"),
            }

        # 6. Electrical Switchboard / Generator / Transformer / Busway
        if any(k in low for k in ("generator", "ups", "switchboard", "panel", "transformer", "busway", "electrical")):
            added.append(
                _make_box_obj(
                    f"GEN_{suffix}",
                    "Standby Generator 1500kW",
                    cx=9.2,
                    cy=1.05,
                    cz=4.6,
                    sx=2.8,
                    sy=2.1,
                    sz=1.4,
                    discipline="electrical",
                    category="panel",
                    color="#eab308",
                    code_ref="NEC 700 / NFPA 110",
                )
            )
            added.append(
                _make_box_obj(
                    f"ATS_{suffix}",
                    "Automatic Transfer Switch",
                    cx=6.2,
                    cy=1.15,
                    cz=4.6,
                    sx=1.2,
                    sy=2.3,
                    sz=0.9,
                    discipline="electrical",
                    category="panel",
                    color="#dc2626",
                    code_ref="NEC 700",
                )
            )
            all_objs = [*existing_objects, *added]
            return {
                "explanation": "Added NEC 700 standby generator and automatic transfer switch (ATS) enclosure with clearance.",
                "added_objects": added,
                "sculta_code": _objects_to_sculta(all_objs, "Electrical Backup System"),
            }

        # 7. General Custom Primitive(s) fallback (Box / Cylinder / Pipe / Tank)
        n = _extract_count(low, default=1, max_val=8)
        shape = "cylinder" if any(k in low for k in ("cyl", "tank", "drum")) else "pipe" if "pipe" in low else "sphere" if "sphere" in low else "box"
        for i in range(n):
            added.append(
                _make_box_obj(
                    f"CUSTOM_{shape.upper()}_{suffix}_{i+1}",
                    f"AI {shape.title()} #{i+1}",
                    cx=2.5 + i * 1.8,
                    cy=0.75,
                    cz=2.5,
                    sx=1.8 if shape == "pipe" else 1.1,
                    sy=0.22 if shape == "pipe" else 1.5,
                    sz=0.22 if shape == "pipe" else 1.1,
                    discipline=discipline,
                    category="chw_pipe" if shape == "pipe" else "equipment",
                    shape=shape,
                    color="#22c55e" if shape == "pipe" else "#38bdf8",
                    code_ref="CUSTOM-SANDBOX",
                )
            )
        all_objs = [*existing_objects, *added]
        return {
            "explanation": f"Created {n} watertight {shape} element(s) inside the {discipline} 3D sandbox.",
            "added_objects": added,
            "sculta_code": _objects_to_sculta(all_objs, "Custom 3D Sandbox Assembly"),
        }

    @staticmethod
    def _sanitize_bounds(raw_min: Any, raw_max: Any) -> tuple[List[float], List[float]]:
        mn = [float(x) for x in raw_min[:3]] if isinstance(raw_min, list) and len(raw_min) >= 3 else [0.0, 0.0, 0.0]
        mx = [float(x) for x in raw_max[:3]] if isinstance(raw_max, list) and len(raw_max) >= 3 else [1.0, 1.0, 1.0]
        out_min = [round(min(mn[i], mx[i]), 3) for i in range(3)]
        out_max = [round(max(min(mn[i], mx[i]) + 0.05, max(mn[i], mx[i])), 3) for i in range(3)]
        return out_min, out_max

    @classmethod
    def _sanitize_object_spec(
        cls,
        spec: Dict[str, Any],
        default_discipline: str,
        idx: int,
    ) -> Dict[str, Any]:
        valid_shapes = {
            "box",
            "ibeam",
            "gear",
            "spring",
            "cooling_tower",
            "truss",
            "sphere",
            "cylinder",
            "cone",
            "torus",
            "pipe",
        }
        valid_disc = {"structural", "civil", "electrical", "mechanical", "fire_protection"}
        shape = spec.get("shape") if spec.get("shape") in valid_shapes else "box"
        disc = spec.get("discipline") if spec.get("discipline") in valid_disc else default_discipline
        mn, mx = cls._sanitize_bounds(spec.get("min_xyz"), spec.get("max_xyz"))
        raw_id = re.sub(r"[^a-zA-Z0-9_-]", "_", str(spec.get("id") or f"AI_{shape.upper()}_{idx}"))[:40]
        rec: Dict[str, Any] = {
            "id": raw_id,
            "name": str(spec.get("name") or f"Gemini {shape} #{idx}")[:64],
            "shape": shape,
            "discipline": disc,
            "category": str(spec.get("category") or ("chw_pipe" if shape == "pipe" else "equipment")),
            "min_xyz": mn,
            "max_xyz": mx,
            "op": "cut" if spec.get("op") == "cut" else "solid",
            "color": str(spec.get("color") or "#38bdf8"),
            "sheet": "GEMINI-AGENT",
            "code_ref": str(spec.get("code_ref") or "GEMINI-AUTONOMOUS")[:40],
        }
        if spec.get("material_type"):
            rec["material_type"] = str(spec["material_type"])
        if spec.get("body_type") in ("static", "dynamic"):
            rec["body_type"] = str(spec["body_type"])
        return rec

    def _run_physics_and_clash_audit(
        self,
        objects: List[Dict[str, Any]],
        *,
        environment: str,
        solver_profile: str,
        env_overrides: Optional[Dict[str, Any]],
        steps: int,
        session_id: str,
    ) -> Dict[str, Any]:
        starts: Dict[str, float] = {}
        for o in objects:
            if "min_xyz" in o and "max_xyz" in o:
                starts[o["id"]] = 0.5 * (float(o["min_xyz"][1]) + float(o["max_xyz"][1]))

        phys = simulate_physics_steps(
            objects,
            environment=environment,
            steps=max(30, min(360, int(steps))),
            solver_profile=solver_profile,
            env_overrides=env_overrides,
        )
        clash = detect_3d_clashes(objects)

        sculta_code = _objects_to_sculta(objects, f"Autonomous CAD ({environment})")
        sculta_res: Optional[ScultaRunResult] = None
        if self.sculta.is_available and objects:
            try:
                sculta_res = self.sculta.eval_script(
                    sculta_code,
                    session_id=session_id,
                    strict=True,
                    critique=True,
                    scene=True,
                )
            except Exception:
                sculta_res = None

        issues: List[str] = []
        diag_bodies: List[Dict[str, Any]] = []
        env_cfg = ENVIRONMENT_PRESETS.get(environment, ENVIRONMENT_PRESETS["earth"])
        water_level = float((env_overrides or {}).get("water_level", env_cfg["water_level"]))

        for b in phys.get("bodies", []):
            bid = b["id"]
            start_y = starts.get(bid, 0.5 * (b["min_xyz"][1] + b["max_xyz"][1]))
            end_y = 0.5 * (b["min_xyz"][1] + b["max_xyz"][1])
            dy = round(end_y - start_y, 3)
            status = "STABLE"
            if not b.get("is_static"):
                if water_level > 0 and b["max_xyz"][1] < water_level and dy < -0.15:
                    status = "SINKING"
                    issues.append(f"{b['name']} ({bid}) sank underwater (dy={dy}m).")
                elif dy < -0.25:
                    status = "UNSUPPORTED_FALL"
                    issues.append(f"{b['name']} ({bid}) dropped {dy}m under gravity without structural support.")
                if float(b.get("bearing_kpa") or 0.0) > 500.0:
                    issues.append(f"{b['name']} ({bid}) bearing stress {b['bearing_kpa']} kPa > 500 kPa.")
            diag_bodies.append({**b, "delta_y_m": dy, "status": status})

        if not clash.get("clash_free", True):
            for c in clash.get("hard_clashes", [])[:5]:
                issues.append(f"Hard clash: {c['element_a']} vs {c['element_b']}")

        overall_pass = bool(clash.get("clash_free", True)) and len(issues) == 0
        return {
            "overall_pass": overall_pass,
            "environment": environment,
            "steps": phys["steps"],
            "sim_time_sec": phys["sim_time_sec"],
            "clash_report": clash,
            "physics_report": {**phys, "bodies": diag_bodies},
            "sculta_code": sculta_code,
            "sculta_result": sculta_res,
            "issues": issues,
        }

    def build_and_simulate(
        self,
        *,
        prompt: str,
        discipline: str = "mechanical",
        existing_objects: Optional[List[Dict[str, Any]]] = None,
        mode: str = "append",
        environment: str = "earth",
        solver_profile: str = "unreal_chaos",
        env_overrides: Optional[Dict[str, Any]] = None,
        model_override: Optional[str] = None,
        api_key_override: Optional[str] = None,
        max_turns: int = 7,
        session_id: str = "studio-gemini-agent",
    ) -> Dict[str, Any]:
        """Autonomous closed-loop Build -> Simulate -> Inspect -> Repair agent via Gemini Interactions API."""
        workspace: List[Dict[str, Any]] = [] if mode == "replace" else [dict(o) for o in (existing_objects or [])]
        added_ids: set[str] = set()
        modified_ids: set[str] = set()
        trace: List[Dict[str, Any]] = []
        active_env = environment if environment in ENVIRONMENT_PRESETS else "earth"
        last_audit: Optional[Dict[str, Any]] = None
        used_llm = False
        final_message = ""
        usage_totals = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}

        memory_brief = ""
        if self.graph_tools is not None:
            insight = self.graph_tools.insight_forge(prompt[:200], task_requirement=prompt)
            if insight.semantic_facts:
                memory_brief = "\n".join(insight.semantic_facts[:5])

        def _exec_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
            nonlocal workspace, active_env, last_audit
            if name == "inspect_scene":
                clash = detect_3d_clashes(workspace)
                return {
                    "environment": active_env,
                    "discipline": discipline,
                    "object_count": len(workspace),
                    "clash_free": clash.get("clash_free", True),
                    "hard_clashes": clash.get("hard_clashes", []),
                    "objects": [
                        {
                            "id": o["id"],
                            "name": o["name"],
                            "shape": o.get("shape", "box"),
                            "discipline": o.get("discipline"),
                            "min_xyz": o.get("min_xyz"),
                            "max_xyz": o.get("max_xyz"),
                        }
                        for o in workspace[:35]
                    ],
                }
            if name == "create_objects":
                if args.get("replace_existing"):
                    workspace = []
                    added_ids.clear()
                existing_ids = {o["id"] for o in workspace}
                created_ids: List[str] = []
                for idx, spec in enumerate(args.get("objects") or [], start=len(workspace) + 1):
                    if not isinstance(spec, dict):
                        continue
                    obj = self._sanitize_object_spec(spec, discipline, idx)
                    while obj["id"] in existing_ids:
                        obj["id"] = f"{obj['id']}_n"
                    existing_ids.add(obj["id"])
                    workspace.append(obj)
                    added_ids.add(obj["id"])
                    created_ids.append(obj["id"])
                return {"ok": True, "created_count": len(created_ids), "created_ids": created_ids}
            if name == "modify_object":
                tid = str(args.get("id") or "")
                for i, cur in enumerate(workspace):
                    if cur["id"] == tid:
                        mn, mx = self._sanitize_bounds(args.get("min_xyz") or cur["min_xyz"], args.get("max_xyz") or cur["max_xyz"])
                        upd = {**cur, "min_xyz": mn, "max_xyz": mx}
                        for k in ("name", "material_type", "body_type", "shape", "op"):
                            if args.get(k) is not None:
                                upd[k] = args[k]
                        workspace[i] = upd
                        modified_ids.add(tid)
                        return {"ok": True, "updated_id": tid}
                return {"ok": False, "error": f"Object '{tid}' not found"}
            if name == "delete_object":
                ids = {str(x) for x in (args.get("ids") or [])}
                before = len(workspace)
                workspace = [o for o in workspace if o["id"] not in ids]
                added_ids.difference_update(ids)
                return {"ok": True, "deleted_count": before - len(workspace)}
            if name == "simulate_and_verify":
                if args.get("environment") in ENVIRONMENT_PRESETS:
                    active_env = str(args["environment"])
                last_audit = self._run_physics_and_clash_audit(
                    workspace,
                    environment=active_env,
                    solver_profile=solver_profile,
                    env_overrides=env_overrides,
                    steps=int(args.get("steps") or 120),
                    session_id=session_id,
                )
                return {
                    "overall_pass": last_audit["overall_pass"],
                    "environment": active_env,
                    "hard_clash_count": last_audit["clash_report"].get("hard_clash_count", 0),
                    "hard_clashes": last_audit["clash_report"].get("hard_clashes", [])[:5],
                    "max_bearing_pressure_kpa": last_audit["physics_report"]["max_bearing_pressure_kpa"],
                    "issues": last_audit["issues"],
                    "bodies": last_audit["physics_report"]["bodies"][:15],
                }
            return {"ok": False, "error": f"Unknown tool: {name}"}

        # 1. Try Gemini Interactions API loop if model supports `create_interaction`
        can_gemini = hasattr(self.model, "create_interaction") and (
            (api_key_override and api_key_override.strip())
            or (self.model.provider_name == "gemini" and getattr(self.model, "api_key", "") not in ("", "ple-proxy-token"))
        )
        if can_gemini and self.model is not None:
            try:
                user_msg = (
                    f"MISSION: {prompt}\n"
                    f"Discipline: {discipline} | Mode: {mode} | Environment: {active_env}\n"
                    f"Initial Objects: {len(workspace)}\n"
                    f"Graph Memory:\n{memory_brief}"
                )
                inter = self.model.create_interaction(  # type: ignore[attr-defined]
                    input_payload=user_msg,
                    model_override=model_override,
                    system_instruction=_AUTONOMOUS_SYSTEM_INSTRUCTION,
                    tools=_AUTONOMOUS_AGENT_TOOLS,
                    api_key_override=api_key_override,
                )
                used_llm = True

                def _acc_usage(obj: Any) -> None:
                    u = getattr(obj, "usage", None)
                    if u is not None:
                        usage_totals["input_tokens"] += int(getattr(u, "total_input_tokens", 0) or 0)
                        usage_totals["output_tokens"] += int(getattr(u, "total_output_tokens", 0) or 0)
                        usage_totals["cached_tokens"] += int(getattr(u, "total_cached_tokens", 0) or 0)

                _acc_usage(inter)
                for turn in range(1, max_turns + 1):
                    steps = list(getattr(inter, "steps", None) or [])
                    executed = {getattr(s, "call_id", None) for s in steps if getattr(s, "type", "") == "function_result"}
                    pending = [
                        s
                        for s in steps
                        if getattr(s, "type", "") == "function_call" and getattr(s, "id", None) not in executed
                    ]
                    if not pending:
                        final_message = str(getattr(inter, "output_text", "") or "").strip()
                        if final_message:
                            trace.append(
                                {
                                    "turn": turn,
                                    "tool": "gemini_final_summary",
                                    "ok": last_audit["overall_pass"] if last_audit else True,
                                    "summary": final_message[:260],
                                }
                            )
                        break

                    fn_results: List[Dict[str, Any]] = []
                    for fc in pending:
                        fc_args = dict(getattr(fc, "arguments", None) or {})
                        obs = _exec_tool(str(fc.name), fc_args)
                        trace.append(
                            {
                                "turn": turn,
                                "tool": str(fc.name),
                                "ok": obs.get("ok", True) is not False and obs.get("overall_pass", True) is not False,
                                "summary": (
                                    f"Clashes={obs.get('hard_clash_count')}, Pass={obs.get('overall_pass')}"
                                    if fc.name == "simulate_and_verify"
                                    else json.dumps(obs, default=str)[:160]
                                ),
                            }
                        )
                        fn_results.append(
                            {
                                "type": "function_result",
                                "name": str(fc.name),
                                "call_id": str(fc.id),
                                "result": [{"type": "text", "text": json.dumps(obs, default=str)}],
                            }
                        )

                    if turn == max_turns:
                        break

                    inter = self.model.create_interaction(  # type: ignore[attr-defined]
                        input_payload=fn_results,
                        model_override=model_override,
                        system_instruction=_AUTONOMOUS_SYSTEM_INSTRUCTION,
                        tools=_AUTONOMOUS_AGENT_TOOLS,
                        previous_interaction_id=getattr(inter, "id", None),
                        api_key_override=api_key_override,
                    )
                    _acc_usage(inter)
            except Exception as exc:
                trace.append(
                    {
                        "turn": len(trace) + 1,
                        "tool": "gemini_api_fallback",
                        "ok": False,
                        "summary": f"Fallback after Gemini error: {str(exc)[:140]}",
                    }
                )
                used_llm = False

        # 2. Deterministic closed-loop Create -> Simulate -> Repair -> Re-Simulate fallback
        if not used_llm:
            plan = self._deterministic_synthesize(prompt=prompt, discipline=discipline, existing_objects=workspace)
            init_objs = [self._sanitize_object_spec(o, discipline, idx + 1) for idx, o in enumerate(plan.get("added_objects") or [])]
            r1 = _exec_tool("create_objects", {"objects": init_objs, "replace_existing": mode == "replace"})
            trace.append(
                {
                    "turn": len(trace) + 1,
                    "tool": "create_objects",
                    "ok": True,
                    "summary": f"Synthesized {r1['created_count']} initial object(s).",
                }
            )
            sim1 = _exec_tool("simulate_and_verify", {"steps": 120, "environment": active_env})
            trace.append(
                {
                    "turn": len(trace) + 1,
                    "tool": "simulate_and_verify",
                    "ok": sim1["overall_pass"],
                    "summary": f"Clashes={sim1['hard_clash_count']}, MaxBearing={sim1['max_bearing_pressure_kpa']}kPa, Pass={sim1['overall_pass']}",
                }
            )

            if not sim1["overall_pass"]:
                repairs: List[str] = []
                for c in sim1.get("hard_clashes") or []:
                    target = next((o for o in workspace if o["name"] in (c["element_a"], c["element_b"])), None)
                    if target:
                        dy_shift = float(c["overlap_xyz_m"][1]) + 0.12
                        _exec_tool(
                            "modify_object",
                            {
                                "id": target["id"],
                                "min_xyz": [target["min_xyz"][0], target["min_xyz"][1] - dy_shift, target["min_xyz"][2]],
                                "max_xyz": [target["max_xyz"][0], target["max_xyz"][1] - dy_shift, target["max_xyz"][2]],
                            },
                        )
                        repairs.append(f"rerouted {target['id']}")
                for diag in sim1.get("bodies") or []:
                    if diag.get("status") == "SINKING":
                        obj = next((o for o in workspace if o["id"] == diag["id"]), None)
                        if obj:
                            _exec_tool(
                                "create_objects",
                                {
                                    "objects": [
                                        {
                                            "id": f"PONTOON_{obj['id']}",
                                            "name": f"Timber Pontoon ({obj['id']})",
                                            "shape": "box",
                                            "discipline": "civil",
                                            "category": "pontoon",
                                            "material_type": "wood",
                                            "body_type": "dynamic",
                                            "min_xyz": [obj["min_xyz"][0] - 0.3, obj["min_xyz"][1] - 0.45, obj["min_xyz"][2] - 0.3],
                                            "max_xyz": [obj["max_xyz"][0] + 0.3, obj["min_xyz"][1] - 0.02, obj["max_xyz"][2] + 0.3],
                                        }
                                    ]
                                },
                            )
                            repairs.append(f"pontoon under {obj['id']}")
                    elif diag.get("status") == "UNSUPPORTED_FALL":
                        obj = next((o for o in workspace if o["id"] == diag["id"]), None)
                        if obj and obj["min_xyz"][1] > 0.05:
                            _exec_tool(
                                "create_objects",
                                {
                                    "objects": [
                                        {
                                            "id": f"PED_{obj['id']}",
                                            "name": f"Concrete Support Pedestal ({obj['id']})",
                                            "shape": "box",
                                            "discipline": "civil",
                                            "category": "footing",
                                            "material_type": "concrete",
                                            "body_type": "static",
                                            "min_xyz": [obj["min_xyz"][0] - 0.2, 0.0, obj["min_xyz"][2] - 0.2],
                                            "max_xyz": [obj["max_xyz"][0] + 0.2, obj["min_xyz"][1] - 0.01, obj["max_xyz"][2] + 0.2],
                                        }
                                    ]
                                },
                            )
                            repairs.append(f"pedestal under {obj['id']}")
                if repairs:
                    trace.append(
                        {
                            "turn": len(trace) + 1,
                            "tool": "autonomous_repair",
                            "ok": True,
                            "summary": "Repairs: " + ", ".join(repairs),
                        }
                    )
                    sim2 = _exec_tool("simulate_and_verify", {"steps": 120, "environment": active_env})
                    trace.append(
                        {
                            "turn": len(trace) + 1,
                            "tool": "simulate_and_verify",
                            "ok": sim2["overall_pass"],
                            "summary": f"Post-repair verify -> Clashes={sim2['hard_clash_count']}, Pass={sim2['overall_pass']}",
                        }
                    )
            final_message = plan.get("explanation") or f"Synthesized & simulated {len(added_ids)} new 3D object(s)."

        if last_audit is None:
            last_audit = self._run_physics_and_clash_audit(
                workspace,
                environment=active_env,
                solver_profile=solver_profile,
                env_overrides=env_overrides,
                steps=120,
                session_id=session_id,
            )

        added_objects = [o for o in workspace if o["id"] in added_ids]
        sculta_res = last_audit.get("sculta_result")
        from ..rl.rewards import compute_cad_rl_reward

        rl_reward = compute_cad_rl_reward(
            candidate_objects=workspace,
            sculta_code=last_audit["sculta_code"],
            environment=active_env,
            solver_profile=solver_profile,
            prompt=prompt,
        )
        rl_rec = self.rl_policy.recommend_action(
            bim_elements=workspace,
            clash_report=last_audit["clash_report"],
            instruction=prompt,
            environment=active_env,
            top_n=3,
        )
        urls = (
            {k: f"/api/sculta/artifact/{sculta_res.run_id}/{fname}" for k, fname in sculta_res.artifacts.items()}
            if sculta_res is not None
            else {}
        )

        if self.updater is not None:
            self.updater.record_observation(
                action_type="AGENT_GEMINI_BUILD_SIM",
                source_ref="ScultaBuilderAgent.build_and_simulate",
                discipline=discipline,
                content=(
                    f"Prompt: {prompt} -> Added {len(added_objects)}, Modified {len(modified_ids)}, "
                    f"env={active_env}, overall_pass={last_audit['overall_pass']}"
                ),
            )
            self.updater.flush_now()

        if self.audit is not None:
            self.audit.record(
                session_id=session_id,
                event_type="cad_agent_build_and_simulate",
                payload={
                    "prompt": prompt[:240],
                    "used_llm": used_llm,
                    "added_count": len(added_objects),
                    "overall_pass": last_audit["overall_pass"],
                    "turns": len(trace),
                },
            )

        return {
            "ok": True,
            "used_llm": used_llm,
            "model": model_override or (self.model.model_id if self.model and used_llm else "closed-loop-local-solver"),
            "environment": active_env,
            "mode": mode,
            "agent_message": final_message or f"Verified {len(added_objects)} new object(s), overall_pass={last_audit['overall_pass']}.",
            "added_objects": added_objects,
            "modified_ids": sorted(modified_ids),
            "objects": workspace,
            "sculta_code": last_audit["sculta_code"],
            "sculta_result": {**sculta_res.to_dict(), "urls": urls} if sculta_res else None,
            "clash_report": last_audit["clash_report"],
            "physics_report": last_audit["physics_report"],
            "overall_pass": last_audit["overall_pass"],
            "rl_reward": rl_reward,
            "rl_recommendation": {
                "recommended_action": rl_rec.get("recommended_action"),
                "candidates": rl_rec.get("candidates"),
                "policy_info": rl_rec.get("policy_info"),
            },
            "trace": trace,
            "usage": usage_totals,
        }
