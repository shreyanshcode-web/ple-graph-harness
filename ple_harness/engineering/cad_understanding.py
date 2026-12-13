"""Deep Multi-Format CAD / BIM Understanding, Geometry Feature Extraction & Model Context Encoding.

Understands:
- IFC4 / IFC2x3 & ISO-10303 STEP B-Rep (IFCSIUNIT, IFCLOCALPLACEMENT chains, IFCCARTESIANPOINT, profiles, storeys, grids)
- AutoCAD DXF (LINE, LWPOLYLINE, CIRCLE, ARC, INSERT, DIMENSION, TEXT/MTEXT, layer bounds & centerlines)
- 3D Mesh / CAD interchange: STL (binary + ASCII watertight/volume/area), OBJ (groups/faces/bounds), GLB/glTF (nodes/accessors)
- Sculta-Pipe CAD scripts (primitives, clearances, boolean ops, syntax/comment validation)
- Engineering callout, code clause, unit mix, and revision supersession extraction
"""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .solvers import detect_3d_clashes

_CODE_PATTERNS = re.compile(
    r"\b(?:ACI\s*318(?:-\d+)?|AISC\s*360(?:-\d+)?|ASCE\s*7(?:-\d+)?|ASHRAE\s*90\.1|NFPA\s*13|NEC\s*(?:210|220|250|430)(?:\.\d+)?|IBC\s*20\d{2}|IEEE\s*C57|AWS\s*D1\.1|ASTM\s*[A-Z]\d+)\b",
    re.IGNORECASE,
)
_UNIT_TAG_RE = re.compile(
    r"\b(-?\d+(?:\.\d+)?)\s*(mm|cm|m|ft|in|kips?|kN|MPa|GPa|kPa|psi|ksi|psf|GPM|CFM|L/s|kW|MW|tons?|kV|V|A)\b",
    re.IGNORECASE,
)
_REVISION_RE = re.compile(
    r"\b(?:Rev\.?\s*[A-Z0-9]+|Addendum\s*\d+|Bulletin\s*\d+|SUPERSEDED|ASI[-\s]?\d+|RFI[-\s]?\d+|Issued\s+For\s+(?:Construction|Review|Permit))\b",
    re.IGNORECASE,
)

_IFC_STMT_RE = re.compile(r"^(#\d+)\s*=\s*([A-Z0-9_]+)\((.*)\)\s*;\s*$", re.IGNORECASE)
_STEP_STR_RE = re.compile(r"'([^']*)'")
_STEP_REFS_RE = re.compile(r"#\d+")


def _split_step_args(args: str) -> List[str]:
    out: List[str] = []
    cur: List[str] = []
    depth = 0
    in_str = False
    for ch in args:
        if ch == "'":
            in_str = not in_str
        elif not in_str:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                out.append("".join(cur).strip())
                cur = []
                continue
        cur.append(ch)
    if cur or args.endswith(","):
        out.append("".join(cur).strip())
    return out


def _layer_discipline_and_category(layer: str, name: str = "") -> Tuple[str, str]:
    tag = f"{layer} {name}".upper()
    if any(k in tag for k in ("DUCT", "HVAC", "SUPPLY", "RETURN", "CHW", "PUMP", "AHU", "CHILLER", "COOLING", "M-")):
        cat = "chw_pipe" if ("CHW" in tag or "PIPE" in tag) else "duct"
        return "mechanical", cat
    if any(k in tag for k in ("SPRN", "FIRE", "FP-", "SPRINKLER")):
        return "fire_protection", "sprinkler"
    if any(k in tag for k in ("ELEC", "POWR", "E-", "BUS", "FEEDER", "PANEL", "CABLE", "XFMR")):
        return "electrical", "panel"
    if any(k in tag for k in ("FOOT", "SLAB", "CIVIL", "GRAD", "C-", "FOUND")):
        return "civil", "footing"
    if any(k in tag for k in ("COL", "COLUMN")):
        return "structural", "column"
    if any(k in tag for k in ("BEAM", "GIRDER", "S-BEAM", "S-FRAM", "TRUSS")):
        return "structural", "beam"
    return "structural", "member"


def deep_parse_dxf(text: str, source_name: str) -> Dict[str, Any]:
    """Deep geometric DXF extractor resolving layer extents, coordinates, blocks, dims, and BIM boxes."""
    lines = [ln.rstrip("\r\n") for ln in (text or "").splitlines()]
    layers: Dict[str, Dict[str, Any]] = {}
    callouts: List[str] = []
    blocks: List[str] = []
    entity_counts: Dict[str, int] = {}
    dimensions: List[Dict[str, Any]] = []
    units_seen: set[str] = set()
    codes_seen: set[str] = set()

    def _finish_entity(ent: Dict[str, Any]) -> None:
        etype = ent.get("type", "")
        if not etype or etype in ("SECTION", "ENDSEC", "EOF", "TABLE", "ENDTAB", "ENDSEQ"):
            return
        entity_counts[etype] = entity_counts.get(etype, 0) + 1
        layer = ent.get("layer") or "0"
        lb = layers.setdefault(
            layer,
            {"count": 0, "min_x": 1e18, "min_y": 1e18, "min_z": 1e18, "max_x": -1e18, "max_y": -1e18, "max_z": -1e18, "length_m": 0.0},
        )
        lb["count"] += 1

        pts: List[Tuple[float, float, float]] = list(ent.get("pts", []))
        if "x1" in ent and "y1" in ent:
            pts.append((ent["x1"], ent["y1"], ent.get("z1", 0.0)))
        if "x2" in ent and "y2" in ent:
            pts.append((ent["x2"], ent["y2"], ent.get("z2", 0.0)))
            lb["length_m"] += math.dist(
                (ent["x1"], ent["y1"], ent.get("z1", 0.0)),
                (ent["x2"], ent["y2"], ent.get("z2", 0.0)),
            )
        if etype in ("CIRCLE", "ARC") and "x1" in ent and "r" in ent:
            r = abs(float(ent["r"]))
            pts.append((ent["x1"] - r, ent["y1"] - r, ent.get("z1", 0.0)))
            pts.append((ent["x1"] + r, ent["y1"] + r, ent.get("z1", 0.0)))

        for px, py, pz in pts:
            lb["min_x"] = min(lb["min_x"], px)
            lb["min_y"] = min(lb["min_y"], py)
            lb["min_z"] = min(lb["min_z"], pz)
            lb["max_x"] = max(lb["max_x"], px)
            lb["max_y"] = max(lb["max_y"], py)
            lb["max_z"] = max(lb["max_z"], pz)

        txt = ent.get("text", "")
        if txt:
            clean_txt = txt.strip()
            callouts.append(f"[{layer}] {clean_txt}")
            for _, _, u in [(m.group(0), m.group(1), m.group(2)) for m in _UNIT_TAG_RE.finditer(clean_txt)]:
                units_seen.add(u)
            for cm in _CODE_PATTERNS.finditer(clean_txt):
                codes_seen.add(cm.group(0).upper())

        if etype == "INSERT" and ent.get("block"):
            blocks.append(f"{ent['block']}@{layer}")
        if etype == "DIMENSION":
            dimensions.append({"layer": layer, "text": txt, "value": ent.get("dim_val")})

    current: Dict[str, Any] = {}
    in_entities = False
    i = 0
    while i + 1 < len(lines):
        code = lines[i].strip()
        val = lines[i + 1].strip()
        i += 2

        if code == "2" and val.upper() == "ENTITIES":
            in_entities = True
            continue
        if code == "0" and val.upper() == "ENDSEC" and in_entities:
            _finish_entity(current)
            current = {}
            in_entities = False
            continue
        if code == "0":
            _finish_entity(current)
            current = {"type": val.upper(), "pts": []}
            continue

        if not current:
            continue
        if code == "8":
            current["layer"] = val
        elif code == "2":
            current["block"] = val
        elif code in ("1", "3"):
            current["text"] = f"{current.get('text', '')} {val}".strip()
        elif code == "10":
            try:
                fx = float(val)
                current["x1"] = fx
                if current.get("type") in ("LWPOLYLINE", "POLYLINE"):
                    current["_px"] = fx
            except ValueError:
                pass
        elif code == "20":
            try:
                fy = float(val)
                current["y1"] = fy
                if "_px" in current:
                    current["pts"].append((current.pop("_px"), fy, 0.0))
            except ValueError:
                pass
        elif code == "30":
            try:
                current["z1"] = float(val)
            except ValueError:
                pass
        elif code == "11":
            try:
                current["x2"] = float(val)
            except ValueError:
                pass
        elif code == "21":
            try:
                current["y2"] = float(val)
            except ValueError:
                pass
        elif code == "31":
            try:
                current["z2"] = float(val)
            except ValueError:
                pass
        elif code == "40":
            try:
                current["r"] = float(val)
            except ValueError:
                pass
        elif code == "42":
            try:
                current["dim_val"] = float(val)
            except ValueError:
                pass

    _finish_entity(current)

    bim_elements: List[Dict[str, Any]] = []
    clean_layers: Dict[str, Any] = {}
    for layer_name, lb in sorted(layers.items()):
        if lb["min_x"] < 1e17:
            # Convert DXF CAD (X, Y plan, Z elev) -> Three.js Y-up (X, Y_elev, Z_plan)
            dx = max(0.15, round(lb["max_x"] - lb["min_x"], 3))
            dy_plan = max(0.15, round(lb["max_y"] - lb["min_y"], 3))
            dz_elev = max(0.25, round(lb["max_z"] - lb["min_z"], 3))
            # Normalize millimeter sheets (>250 units span) to meters
            scale = 0.001 if max(dx, dy_plan, abs(lb["max_x"]), abs(lb["max_y"])) > 250.0 else 1.0
            min_xyz = [
                round(lb["min_x"] * scale, 3),
                round(lb["min_z"] * scale, 3),
                round(lb["min_y"] * scale, 3),
            ]
            max_xyz = [
                round((lb["min_x"] + dx) * scale, 3),
                round((lb["min_z"] + dz_elev) * scale, 3),
                round((lb["min_y"] + dy_plan) * scale, 3),
            ]
            clean_layers[layer_name] = {
                "count": lb["count"],
                "length_m": round(lb["length_m"] * scale, 3),
                "min_xyz_m": min_xyz,
                "max_xyz_m": max_xyz,
                "unit_scale_applied": scale,
            }
            layer_upper = layer_name.upper()
            is_annotation_only = any(
                tag in layer_upper for tag in ("ANNO", "TEXT", "DIM", "DEFPOINTS", "TITLE", "BORDER", "GRID", "NOTES")
            )
            if layer_name != "0" and lb["count"] >= 1 and not is_annotation_only:
                disc, cat = _layer_discipline_and_category(layer_name)
                bim_elements.append(
                    {
                        "id": f"DXF-{layer_name[:18]}",
                        "name": f"DXF Layer {layer_name} ({lb['count']} entities)",
                        "shape": "pipe" if cat in ("chw_pipe", "sprinkler") else ("ibeam" if cat in ("beam", "column") else "box"),
                        "discipline": disc,
                        "category": cat,
                        "min_xyz": min_xyz,
                        "max_xyz": max_xyz,
                        "sheet": source_name,
                        "code_ref": sorted(codes_seen)[0] if codes_seen else "DXF-CAD",
                    }
                )
        else:
            clean_layers[layer_name] = {"count": lb["count"]}

    return {
        "source": source_name,
        "format": "dxf",
        "layers": sorted(layers.keys()),
        "layer_geometry": clean_layers,
        "entity_counts": entity_counts,
        "callouts": callouts[:160],
        "blocks": sorted(set(blocks))[:60],
        "dimensions": dimensions[:60],
        "units_detected": sorted(units_seen),
        "codes_detected": sorted(codes_seen),
        "bim_elements": bim_elements[:80],
    }


def deep_parse_ifc_step(text: str, source_name: str) -> Dict[str, Any]:
    """Deep IFC4/IFC2x3 & STEP B-Rep parser resolving units, placement chains, and 3D bounding boxes."""
    entities: Dict[str, Tuple[str, List[str]]] = {}
    counts: Dict[str, int] = {}
    points: Dict[str, List[float]] = {}
    placements_3d: Dict[str, List[float]] = {}
    local_placements: Dict[str, Tuple[Optional[str], Optional[str]]] = {}
    storeys: List[Dict[str, Any]] = []
    grids: List[str] = []
    unit_scale = 1.0

    for raw_line in (text or "").splitlines():
        m = _IFC_STMT_RE.match(raw_line.strip())
        if not m:
            continue
        eid, etype, arg_str = m.group(1), m.group(2).upper(), m.group(3)
        counts[etype] = counts.get(etype, 0) + 1
        args = _split_step_args(arg_str)
        entities[eid] = (etype, args)

        if etype in ("IFCCARTESIANPOINT", "CARTESIAN_POINT"):
            coord_str = args[-1] if args else ""
            nums = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", coord_str)
            if nums:
                coords = [float(x) for x in nums[:3]]
                while len(coords) < 3:
                    coords.append(0.0)
                points[eid] = coords
        elif etype == "IFCSIUNIT" and "LENGTHUNIT" in arg_str.upper():
            up = arg_str.upper()
            if "MILLI" in up:
                unit_scale = 0.001
            elif "CENTI" in up:
                unit_scale = 0.01
        elif etype in ("IFCAXIS2PLACEMENT3D", "AXIS2_PLACEMENT_3D") and args:
            ref = args[0] if args[0].startswith("#") else (args[1] if len(args) > 1 and args[1].startswith("#") else "")
            if ref in points:
                placements_3d[eid] = points[ref]
        elif etype == "IFCLOCALPLACEMENT" and len(args) >= 2:
            parent_ref = args[0] if args[0].startswith("#") else None
            rel_ref = args[1] if args[1].startswith("#") else None
            local_placements[eid] = (parent_ref, rel_ref)
        elif etype == "IFCBUILDINGSTOREY":
            strs = _STEP_STR_RE.findall(arg_str)
            name = strs[1] if len(strs) > 1 and strs[1] else eid
            storeys.append({"id": eid, "name": name})
        elif etype in ("IFCGRIDAXIS", "IFCGRID"):
            strs = _STEP_STR_RE.findall(arg_str)
            if strs:
                grids.append(strs[0])

    def _resolve_placement(pid: Optional[str], depth: int = 0) -> Tuple[float, float, float]:
        if not pid or depth > 12 or pid not in local_placements:
            return (0.0, 0.0, 0.0)
        parent_ref, rel_ref = local_placements[pid]
        px, py, pz = _resolve_placement(parent_ref, depth + 1)
        dx, dy, dz = (0.0, 0.0, 0.0)
        if rel_ref and rel_ref in placements_3d:
            dx, dy, dz = placements_3d[rel_ref]
        elif rel_ref and rel_ref in entities:
            _, rargs = entities[rel_ref]
            if rargs and rargs[0] in points:
                dx, dy, dz = points[rargs[0]]
        return (px + dx * unit_scale, py + dy * unit_scale, pz + dz * unit_scale)

    def _extract_dims(repr_ref: Optional[str]) -> Tuple[float, float, float]:
        default_dims = (0.6, 0.6, 2.8)
        if not repr_ref or repr_ref not in entities:
            return default_dims
        queue = [repr_ref]
        visited = set()
        while queue and len(visited) < 25:
            cur = queue.pop(0)
            if cur in visited or cur not in entities:
                continue
            visited.add(cur)
            ct, cargs = entities[cur]
            if ct == "IFCBOUNDINGBOX" and len(cargs) >= 4:
                try:
                    return (
                        max(0.05, float(cargs[1]) * unit_scale),
                        max(0.05, float(cargs[2]) * unit_scale),
                        max(0.05, float(cargs[3]) * unit_scale),
                    )
                except ValueError:
                    pass
            if ct == "IFCEXTRUDEDAREASOLID" and len(cargs) >= 4:
                try:
                    depth_z = max(0.05, float(cargs[3]) * unit_scale)
                except ValueError:
                    depth_z = 2.5
                sx, sy = 0.5, 0.5
                prof_ref = cargs[0] if cargs[0].startswith("#") else None
                if prof_ref and prof_ref in entities:
                    pt, pargs = entities[prof_ref]
                    if "RECTANGLE" in pt and len(pargs) >= 5:
                        try:
                            sx = max(0.05, float(pargs[3]) * unit_scale)
                            sy = max(0.05, float(pargs[4]) * unit_scale)
                        except ValueError:
                            pass
                    elif "CIRCLE" in pt and len(pargs) >= 4:
                        try:
                            r = max(0.03, float(pargs[3]) * unit_scale)
                            sx, sy = 2 * r, 2 * r
                        except ValueError:
                            pass
                return (sx, sy, depth_z)
            for ref in _STEP_REFS_RE.findall(",".join(cargs)):
                if ref not in visited:
                    queue.append(ref)
        return default_dims

    bim_types = {
        "IFCBEAM": ("structural", "beam", "ibeam"),
        "IFCCOLUMN": ("structural", "column", "ibeam"),
        "IFCWALL": ("structural", "wall", "box"),
        "IFCWALLSTANDARDCASE": ("structural", "wall", "box"),
        "IFCSLAB": ("structural", "slab", "box"),
        "IFCFOOTING": ("civil", "footing", "box"),
        "IFCPIPESEGMENT": ("mechanical", "chw_pipe", "pipe"),
        "IFCDUCTSEGMENT": ("mechanical", "duct", "box"),
        "IFCFIRESUPPRESSIONTERMINAL": ("fire_protection", "sprinkler", "cylinder"),
        "IFCAIRTERMINAL": ("mechanical", "diffuser", "box"),
        "IFCFLOWSEGMENT": ("mechanical", "pipe", "pipe"),
        "IFCFLOWCONTROLLER": ("mechanical", "valve", "cylinder"),
    }

    elements: List[Dict[str, Any]] = []
    for eid, (etype, args) in entities.items():
        if etype in bim_types:
            disc, cat, shape = bim_types[etype]
            strs = [_STEP_STR_RE.findall(a)[0] for a in args if _STEP_STR_RE.findall(a)]
            global_id = strs[0] if strs else eid
            name = strs[1] if len(strs) > 1 and strs[1] else f"{etype}_{eid}"

            placement_ref = next((a for a in args if a in local_placements), None)
            ox, oy_plan, oz_elev = _resolve_placement(placement_ref)
            sx, sy_plan, sz_elev = _extract_dims(next((a for a in args if a.startswith("#") and a != placement_ref), None))

            # Canonical Three.js Y-up (X=ox, Y=oz_elev, Z=oy_plan)
            min_xyz = [round(ox - sx * 0.5, 4), round(oz_elev, 4), round(oy_plan - sy_plan * 0.5, 4)]
            max_xyz = [round(ox + sx * 0.5, 4), round(oz_elev + sz_elev, 4), round(oy_plan + sy_plan * 0.5, 4)]
            elements.append(
                {
                    "id": eid.lstrip("#"),
                    "global_id": global_id,
                    "ifc_type": etype,
                    "name": name,
                    "shape": shape,
                    "discipline": disc,
                    "category": cat,
                    "min_xyz": min_xyz,
                    "max_xyz": max_xyz,
                    "sheet": source_name,
                    "code_ref": "IFC4",
                }
            )
        elif etype in ("PRODUCT", "MANIFOLD_SOLID_BREP", "NEXT_ASSEMBLY_USAGE_OCCURRENCE"):
            strs = [_STEP_STR_RE.findall(a)[0] for a in args if _STEP_STR_RE.findall(a)]
            name = strs[0] if strs else f"{etype}_{eid}"
            elements.append(
                {
                    "id": f"STEP_{eid.lstrip('#')}",
                    "ifc_type": etype,
                    "name": name,
                    "shape": "box",
                    "discipline": "mechanical",
                    "category": "brep_part",
                    "min_xyz": [0.0, 0.0, 0.0],
                    "max_xyz": [1.0, 1.0, 1.0],
                    "sheet": source_name,
                    "code_ref": "ISO-10303-STEP",
                }
            )

    # Also compute global Cartesian point envelope for STEP assemblies
    pt_bounds: Optional[Dict[str, List[float]]] = None
    if points:
        xs = [p[0] * unit_scale for p in points.values()]
        ys = [p[2] * unit_scale for p in points.values()]
        zs = [p[1] * unit_scale for p in points.values()]
        pt_bounds = {
            "min_xyz": [round(min(xs), 4), round(min(ys), 4), round(min(zs), 4)],
            "max_xyz": [round(max(xs), 4), round(max(ys), 4), round(max(zs), 4)],
        }

    schema = "IFC4" if "IFC4" in text[:1500].upper() else ("STEP" if "ISO-10303" in text[:1500].upper() else "IFC")
    clash_report = detect_3d_clashes(elements) if len(elements) >= 2 else {"clash_free": True, "hard_clash_count": 0}

    return {
        "source": source_name,
        "format": schema.lower(),
        "schema": schema,
        "length_unit_scale_m": unit_scale,
        "entity_counts": counts,
        "storeys": storeys,
        "grids": grids[:40],
        "elements": elements[:200],
        "bim_elements": elements[:200],
        "cartesian_points_count": len(points),
        "cartesian_bounds_m": pt_bounds,
        "clash_report": clash_report,
    }


def deep_parse_stl(data: bytes, source_name: str) -> Dict[str, Any]:
    """Parse ASCII or Binary STL mesh -> bounds, triangle count, surface area, signed volume, manifold check."""
    is_ascii = data.lstrip()[:5].lower() == b"solid" and b"facet normal" in data[:4096].lower()
    tris: List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]] = []

    if is_ascii:
        text = data.decode("utf-8", errors="replace")
        verts = [
            (float(m.group(1)), float(m.group(3)), float(m.group(2)))  # map CAD Z-up -> Y-up
            for m in re.finditer(
                r"vertex\s+(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)",
                text,
            )
        ]
        for i in range(0, len(verts) - 2, 3):
            tris.append((verts[i], verts[i + 1], verts[i + 2]))
    elif len(data) >= 84:
        tri_count = struct.unpack("<I", data[80:84])[0]
        max_possible = (len(data) - 84) // 50
        for idx in range(min(tri_count, max_possible, 120_000)):
            off = 84 + idx * 50
            vals = struct.unpack("<12fH", data[off : off + 50])
            # Convert STL Z-up (vals[3..11]) -> Three.js Y-up
            v0 = (float(vals[3]), float(vals[5]), float(vals[4]))
            v1 = (float(vals[6]), float(vals[8]), float(vals[7]))
            v2 = (float(vals[9]), float(vals[11]), float(vals[10]))
            tris.append((v0, v1, v2))

    if not tris:
        return {"source": source_name, "format": "stl", "triangle_count": 0, "watertight": False, "bim_elements": []}

    min_v = [1e18, 1e18, 1e18]
    max_v = [-1e18, -1e18, -1e18]
    area = 0.0
    signed_vol = 0.0
    edge_counts: Dict[Tuple[Tuple[int, int, int], Tuple[int, int, int]], int] = {}

    def _q(p: Tuple[float, float, float]) -> Tuple[int, int, int]:
        return (round(p[0] * 10000), round(p[1] * 10000), round(p[2] * 10000))

    for v0, v1, v2 in tris:
        for p in (v0, v1, v2):
            for ax in range(3):
                min_v[ax] = min(min_v[ax], p[ax])
                max_v[ax] = max(max_v[ax], p[ax])

        ax, ay, az = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
        bx, by, bz = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
        cx, cy, cz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
        area += 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)
        signed_vol += (
            v0[0] * (v1[1] * v2[2] - v1[2] * v2[1])
            - v0[1] * (v1[0] * v2[2] - v1[2] * v2[0])
            + v0[2] * (v1[0] * v2[1] - v1[1] * v2[0])
        ) / 6.0

        q0, q1, q2 = _q(v0), _q(v1), _q(v2)
        for ea, eb in ((q0, q1), (q1, q2), (q2, q0)):
            key = (ea, eb) if ea < eb else (eb, ea)
            edge_counts[key] = edge_counts.get(key, 0) + 1

    boundary_edges = sum(1 for c in edge_counts.values() if c == 1)
    non_manifold = sum(1 for c in edge_counts.values() if c > 2)
    watertight = boundary_edges == 0 and non_manifold == 0
    min_xyz = [round(x, 4) for x in min_v]
    max_xyz = [round(x, 4) for x in max_v]
    disc, cat = _layer_discipline_and_category(source_name)

    return {
        "source": source_name,
        "format": "stl",
        "encoding": "ascii" if is_ascii else "binary",
        "triangle_count": len(tris),
        "watertight": watertight,
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold,
        "surface_area_m2": round(area, 5),
        "volume_m3": round(abs(signed_vol), 6),
        "min_xyz": min_xyz,
        "max_xyz": max_xyz,
        "bim_elements": [
            {
                "id": f"STL_{Path(source_name).stem[:16]}",
                "name": f"STL Mesh {source_name}",
                "shape": "box",
                "discipline": disc,
                "category": cat,
                "min_xyz": min_xyz,
                "max_xyz": max_xyz,
                "sheet": source_name,
                "code_ref": "STL-MESH",
            }
        ],
    }


def deep_parse_obj(text: str, source_name: str) -> Dict[str, Any]:
    """Parse Wavefront OBJ vertices, faces, named groups, and per-object 3D bounds."""
    vertices: List[Tuple[float, float, float]] = []
    groups: Dict[str, List[Tuple[float, float, float]]] = {}
    current_group = Path(source_name).stem
    face_count = 0

    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cmd = parts[0]
        if cmd == "v" and len(parts) >= 4:
            try:
                pt = (float(parts[1]), float(parts[2]), float(parts[3]))
                vertices.append(pt)
                groups.setdefault(current_group, []).append(pt)
            except ValueError:
                pass
        elif cmd in ("o", "g") and len(parts) >= 2:
            current_group = parts[1]
            groups.setdefault(current_group, [])
        elif cmd == "f":
            face_count += 1

    elements: List[Dict[str, Any]] = []
    for gname, pts in groups.items():
        if not pts:
            continue
        xs, ys, zs = [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]
        min_xyz = [round(min(xs), 4), round(min(ys), 4), round(min(zs), 4)]
        max_xyz = [round(max(xs), 4), round(max(ys), 4), round(max(zs), 4)]
        disc, cat = _layer_discipline_and_category(gname)
        elements.append(
            {
                "id": f"OBJ_{gname[:16]}",
                "name": f"OBJ {gname}",
                "shape": "box",
                "discipline": disc,
                "category": cat,
                "min_xyz": min_xyz,
                "max_xyz": max_xyz,
                "sheet": source_name,
                "code_ref": "OBJ-MESH",
            }
        )

    return {
        "source": source_name,
        "format": "obj",
        "vertex_count": len(vertices),
        "face_count": face_count,
        "groups": list(groups.keys()),
        "bim_elements": elements[:60],
    }


def deep_parse_glb(data: bytes, source_name: str) -> Dict[str, Any]:
    """Inspect binary glTF 2.0 (.glb) JSON chunk for nodes, meshes, materials, and accessor bounds."""
    if len(data) < 20 or data[:4] != b"glTF":
        return {"source": source_name, "format": "glb", "valid": False, "bim_elements": []}
    chunk_len, chunk_type = struct.unpack("<II", data[12:20])
    if chunk_type != 0x4E4F534A or len(data) < 20 + chunk_len:
        return {"source": source_name, "format": "glb", "valid": False, "bim_elements": []}
    gltf = json.loads(data[20 : 20 + chunk_len].decode("utf-8", errors="replace"))
    meshes = gltf.get("meshes") or []
    nodes = gltf.get("nodes") or []
    accessors = gltf.get("accessors") or []
    elements: List[Dict[str, Any]] = []
    for idx, node in enumerate(nodes[:60]):
        m_idx = node.get("mesh")
        if m_idx is None or m_idx >= len(meshes):
            continue
        mesh = meshes[m_idx]
        prim = (mesh.get("primitives") or [{}])[0]
        pos_acc_idx = (prim.get("attributes") or {}).get("POSITION")
        acc = accessors[pos_acc_idx] if pos_acc_idx is not None and pos_acc_idx < len(accessors) else {}
        bmin = acc.get("min") or [0.0, 0.0, 0.0]
        bmax = acc.get("max") or [1.0, 1.0, 1.0]
        tx, ty, tz = (node.get("translation") or [0.0, 0.0, 0.0])[:3]
        name = str(node.get("name") or mesh.get("name") or f"Mesh_{idx}")
        disc, cat = _layer_discipline_and_category(name)
        elements.append(
            {
                "id": f"GLB_{idx}",
                "name": name,
                "shape": "box",
                "discipline": disc,
                "category": cat,
                "min_xyz": [round(float(bmin[0]) + float(tx), 4), round(float(bmin[1]) + float(ty), 4), round(float(bmin[2]) + float(tz), 4)],
                "max_xyz": [round(float(bmax[0]) + float(tx), 4), round(float(bmax[1]) + float(ty), 4), round(float(bmax[2]) + float(tz), 4)],
                "sheet": source_name,
                "code_ref": "GLTF-2.0",
            }
        )
    return {
        "source": source_name,
        "format": "glb",
        "valid": True,
        "mesh_count": len(meshes),
        "node_count": len(nodes),
        "materials": [m.get("name", "mat") for m in (gltf.get("materials") or [])],
        "bim_elements": elements,
    }


def deep_parse_sculta_source(text: str, source_name: str) -> Dict[str, Any]:
    """Analyze Sculta-Pipe Z-up source code for primitives, boolean cuts, clearance checks, and syntax errors."""
    lines = (text or "").splitlines()
    ops = re.findall(r"\b(box|cyl|cylinder|pipe|sphere|gear|cone|torus|helix|shell|subtract|clearance|move|rot)\s*\(", text)
    cpp_comment_lines = [idx + 1 for idx, ln in enumerate(lines) if ln.strip().startswith("//")]
    assignments = re.findall(r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*=", text, re.MULTILINE)
    return {
        "source": source_name,
        "format": "sculta",
        "line_count": len(lines),
        "primitives_and_ops": ops,
        "named_parts": assignments[:40],
        "clearance_checks": ops.count("clearance"),
        "boolean_cuts": ops.count("subtract"),
        "invalid_cpp_comment_lines": cpp_comment_lines,
        "syntax_clean": len(cpp_comment_lines) == 0 and len(ops) > 0,
    }


def extract_cad_state_features(
    *,
    bim_elements: List[Dict[str, Any]],
    clash_report: Optional[Dict[str, Any]] = None,
    file_kinds: Optional[List[str]] = None,
    units_detected: Optional[List[str]] = None,
    codes_detected: Optional[List[str]] = None,
    revision_tags: Optional[List[str]] = None,
    instruction: str = "",
    environment: str = "earth",
) -> np.ndarray:
    """Encode CAD geometry, clashes, file types, codes, and physics regime into a 32-D normalized float32 state."""
    feat = np.zeros(32, dtype=np.float32)
    els = bim_elements or []
    n_el = max(1, len(els))

    # 0..3: Element count & overall envelope size (scaled)
    feat[0] = min(1.0, len(els) / 40.0)
    if els:
        xs = [e["max_xyz"][0] - e["min_xyz"][0] for e in els if len(e.get("max_xyz", [])) == 3]
        ys = [e["max_xyz"][1] - e["min_xyz"][1] for e in els if len(e.get("max_xyz", [])) == 3]
        zs = [e["max_xyz"][2] - e["min_xyz"][2] for e in els if len(e.get("max_xyz", [])) == 3]
        feat[1] = min(1.0, (max(xs) if xs else 0.0) / 30.0)
        feat[2] = min(1.0, (max(ys) if ys else 0.0) / 15.0)
        feat[3] = min(1.0, (max(zs) if zs else 0.0) / 30.0)

    # 4..8: Discipline composition ratios (structural, mechanical, electrical, civil, fire_protection)
    disc_order = ("structural", "mechanical", "electrical", "civil", "fire_protection")
    for idx, d in enumerate(disc_order):
        feat[4 + idx] = sum(1 for e in els if str(e.get("discipline", "")).lower() == d) / n_el

    # 9..11: Clash & gate signals
    cr = clash_report if clash_report is not None else (detect_3d_clashes(els) if els else {"hard_clash_count": 0, "clash_free": True})
    feat[9] = 1.0 if cr.get("clash_free", True) else 0.0
    feat[10] = min(1.0, float(cr.get("hard_clash_count", 0)) / 10.0)
    feat[11] = min(1.0, float(cr.get("clearance_warning_count", 0)) / 10.0)

    # 12..19: CAD & doc modality presence
    kinds = {k.lower() for k in (file_kinds or [])}
    for idx, k in enumerate(("dxf", "ifc", "step", "stl", "obj", "glb", "sculta", "pdf")):
        feat[12 + idx] = 1.0 if k in kinds else 0.0

    # 20..23: Unit mix (SI vs Imperial mixed risk), building codes, revisions, superseded warning
    u_set = {u.lower() for u in (units_detected or [])}
    has_si = any(u in u_set for u in ("m", "mm", "cm", "kn", "kpa", "mpa", "l/s", "kw", "mw"))
    has_imp = any(u in u_set for u in ("ft", "in", "kip", "kips", "psi", "ksi", "psf", "gpm", "cfm", "tons", "ton"))
    feat[20] = 1.0 if (has_si and has_imp) else 0.0  # mixed-unit conversion risk flag!
    feat[21] = min(1.0, len(codes_detected or []) / 6.0)
    rev_list = revision_tags or []
    feat[22] = min(1.0, len(rev_list) / 5.0)
    feat[23] = 1.0 if any("SUPERSEDED" in r.upper() for r in rev_list) else 0.0

    # 24..28: Environment / Physics hazard flags
    env_l = (environment or "earth").lower()
    instr_l = (instruction or "").lower()
    feat[24] = 1.0 if (env_l == "flood" or "flood" in instr_l or "buoyancy" in instr_l) else 0.0
    feat[25] = 1.0 if (env_l == "seismic" or "seismic" in instr_l or "shake" in instr_l) else 0.0
    feat[26] = 1.0 if (env_l == "wind_tunnel" or "wind" in instr_l) else 0.0
    feat[27] = 1.0 if ("gear" in instr_l or "spring" in instr_l or "pendulum" in instr_l) else 0.0
    feat[28] = 1.0 if ("pipe" in instr_l or "duct" in instr_l or "chw" in instr_l or "routing" in instr_l) else 0.0

    # 29..31: Geometry density & structural vs MEP balance
    feat[29] = min(1.0, sum(1 for e in els if e.get("op") == "cut") / 5.0)
    feat[30] = min(1.0, sum(1 for e in els if e.get("body_type", "static") == "dynamic") / n_el)
    feat[31] = 1.0 if len(els) > 0 else 0.0
    return feat


def encode_cad_context_for_model(
    *,
    bim_elements: List[Dict[str, Any]],
    clash_report: Optional[Dict[str, Any]] = None,
    codes_detected: Optional[List[str]] = None,
    units_detected: Optional[List[str]] = None,
    revision_tags: Optional[List[str]] = None,
    file_summaries: Optional[List[str]] = None,
) -> str:
    """Serialize parsed multi-format CAD geometry, clearances, and governing constraints into a compact Model Context Card."""
    els = bim_elements or []
    cr = clash_report if clash_report is not None else (detect_3d_clashes(els) if els else {"clash_free": True, "hard_clash_count": 0, "hard_clashes": []})
    lines = [
        "=== CANONICAL CAD & ENGINEERING MODEL CONTEXT (Y-UP METERS) ===",
        f"Total Elements: {len(els)} | Clash-Free: {cr.get('clash_free', True)} | Hard Clashes: {cr.get('hard_clash_count', 0)}",
        f"Governing Codes: {', '.join(codes_detected or []) or 'Verify project specs'}",
        f"Units Detected: {', '.join(units_detected or []) or 'meters (default)'}",
    ]
    if revision_tags:
        lines.append(f"Revisions / Status Tags: {', '.join(revision_tags[:8])}")
    if cr.get("hard_clashes"):
        lines.append("CRITICAL CLASHES DETECTED:")
        for c in cr["hard_clashes"][:8]:
            lines.append(
                f"  - {c.get('element_a')} <-> {c.get('element_b')} (overlap_m={c.get('overlap_xyz_m')})"
            )
    if els:
        lines.append("CANONICAL BOUNDING BOXES (min_xyz .. max_xyz in meters):")
        for el in els[:25]:
            lines.append(
                f"  - [{el.get('discipline')}/{el.get('category')}] {el.get('name')} ({el.get('id')}): "
                f"{el.get('min_xyz')} .. {el.get('max_xyz')} (sheet={el.get('sheet', '')}, code={el.get('code_ref', '')})"
            )
    if file_summaries:
        lines.append("PARSED CAD/SPEC ARTIFACTS:")
        for fs in file_summaries[:10]:
            lines.append(f"  * {fs}")
    return "\n".join(lines)
