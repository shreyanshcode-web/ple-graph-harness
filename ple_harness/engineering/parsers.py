"""Multi-format engineering workspace parsers (PDF, DXF, IFC4/STEP, CSV, JSON, YAML, MD)."""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .cad_understanding import (
    _CODE_PATTERNS,
    _REVISION_RE,
    _UNIT_TAG_RE,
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
)


@dataclass
class ParsedEngineeringFile:
    path: str
    kind: str
    text_summary: str
    structured: Dict[str, Any] = field(default_factory=dict)
    bim_elements: List[Dict[str, Any]] = field(default_factory=list)


def read_text_auto(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def parse_pdf_text(path: Path, max_pages: int = 60) -> str:
    """Extract PDF text using PyMuPDF if available, else pure-Python pypdf."""
    try:
        import fitz  # type: ignore

        chunks: List[str] = []
        with fitz.open(str(path)) as doc:
            for idx, page in enumerate(doc):
                if idx >= max_pages:
                    break
                txt = page.get_text()
                if txt.strip():
                    chunks.append(f"[Page {idx + 1}]\n{txt}")
        return "\n\n".join(chunks)
    except ImportError:
        pass

    from pypdf import PdfReader

    reader = PdfReader(str(path))
    chunks = []
    for idx, page in enumerate(reader.pages[:max_pages]):
        txt = page.extract_text() or ""
        if txt.strip():
            chunks.append(f"[Page {idx + 1}]\n{txt}")
    return "\n\n".join(chunks)


def parse_dxf_ascii(text: str, source_name: str) -> Dict[str, Any]:
    """Pure-Python ASCII DXF entity/layer/callout extractor (plus ezdxf when available)."""
    lines = [ln.rstrip("\r\n") for ln in text.splitlines()]
    layers = set()
    texts: List[str] = []
    entity_counts: Dict[str, int] = {}

    i = 0
    current_entity = None
    while i + 1 < len(lines):
        code = lines[i].strip()
        val = lines[i + 1].strip()
        if code == "0":
            current_entity = val
            if val not in ("SECTION", "ENDSEC", "EOF", "TABLE", "ENDTAB", "ENDSEQ"):
                entity_counts[val] = entity_counts.get(val, 0) + 1
        elif code == "8" and val:
            layers.add(val)
        elif code in ("1", "3") and current_entity in ("TEXT", "MTEXT", "ATTRIB") and val:
            texts.append(val)
        i += 2

    return {
        "source": source_name,
        "layers": sorted(layers),
        "entity_counts": entity_counts,
        "callouts": texts[:120],
    }


_IFC_ENTITY_RE = re.compile(r"^(#\d+)\s*=\s*(IFC[A-Z0-9_]+)\((.*)\)\s*;", re.IGNORECASE)
_IFC_STR_RE = re.compile(r"'([^']*)'")
_IFC_PT_RE = re.compile(r"IFCCARTESIANPOINT\(\(([^)]+)\)\)", re.IGNORECASE)


def parse_ifc_step(text: str, source_name: str) -> Dict[str, Any]:
    """Pure-Python IFC4 / STEP physical-file inspector extracting BIM entities and coordinates."""
    counts: Dict[str, int] = {}
    elements: List[Dict[str, Any]] = []
    points: Dict[str, List[float]] = {}

    for line in text.splitlines():
        line_s = line.strip()
        m = _IFC_ENTITY_RE.match(line_s)
        if not m:
            continue
        eid, etype, args = m.group(1), m.group(2).upper(), m.group(3)
        counts[etype] = counts.get(etype, 0) + 1

        if etype == "IFCCARTESIANPOINT":
            pt_m = _IFC_PT_RE.search(line_s)
            if pt_m:
                try:
                    coords = [float(x.strip()) for x in pt_m.group(1).split(",")]
                    points[eid] = coords
                except ValueError:
                    pass

        if etype in {
            "IFCBEAM",
            "IFCCOLUMN",
            "IFCWALL",
            "IFCWALLSTANDARDCASE",
            "IFCSLAB",
            "IFCFOOTING",
            "IFCPIPESEGMENT",
            "IFCDUCTSEGMENT",
            "IFCFIRESUPPRESSIONTERMINAL",
            "IFCAIRTERMINAL",
            "IFCFLOWSEGMENT",
        }:
            strs = _IFC_STR_RE.findall(args)
            global_id = strs[0] if len(strs) >= 1 else eid
            name = strs[1] if len(strs) >= 2 and strs[1] else f"{etype}_{eid}"
            elements.append(
                {
                    "id": eid,
                    "global_id": global_id,
                    "ifc_type": etype,
                    "name": name,
                    "source": source_name,
                }
            )

    return {
        "source": source_name,
        "schema": "IFC4" if "IFC4" in text[:1000].upper() else "IFC",
        "entity_counts": counts,
        "elements": elements[:200],
        "cartesian_points_count": len(points),
    }


def _extract_doc_signals(text: str) -> Dict[str, List[str]]:
    codes = sorted({m.group(0).upper() for m in _CODE_PATTERNS.finditer(text or "")})
    units = sorted({m.group(2) for m in _UNIT_TAG_RE.finditer(text or "")})
    revs = sorted({m.group(0) for m in _REVISION_RE.finditer(text or "")})
    return {"codes_detected": codes[:25], "units_detected": units[:25], "revision_tags": revs[:15]}


def parse_engineering_file(path: Path, *, max_chars: int = 16000) -> ParsedEngineeringFile:
    """Parse any engineering or 3D CAD file into clean text, metadata, and canonical BIM boxes."""
    suffix = path.suffix.lower()
    rel_name = path.name

    if suffix == ".pdf":
        text = parse_pdf_text(path)[:max_chars]
        return ParsedEngineeringFile(
            path=str(path),
            kind="pdf",
            text_summary=text,
            structured=_extract_doc_signals(text),
        )

    if suffix == ".stl":
        raw_bytes = path.read_bytes()
        stl = deep_parse_stl(raw_bytes, rel_name)
        summary = (
            f"STL ({stl.get('encoding', 'bin')}) {rel_name}: tris={stl.get('triangle_count', 0)}, "
            f"watertight={stl.get('watertight')}, vol={stl.get('volume_m3', 0)}m3, "
            f"bounds={stl.get('min_xyz')}..{stl.get('max_xyz')}"
        )
        return ParsedEngineeringFile(
            path=str(path),
            kind="stl",
            text_summary=summary,
            structured=stl,
            bim_elements=stl.get("bim_elements", []),
        )

    if suffix == ".glb":
        raw_bytes = path.read_bytes()
        glb = deep_parse_glb(raw_bytes, rel_name)
        summary = (
            f"GLB {rel_name}: valid={glb.get('valid')}, meshes={glb.get('mesh_count', 0)}, "
            f"nodes={glb.get('node_count', 0)}, elements={len(glb.get('bim_elements', []))}"
        )
        return ParsedEngineeringFile(
            path=str(path),
            kind="glb",
            text_summary=summary,
            structured=glb,
            bim_elements=glb.get("bim_elements", []),
        )

    if suffix == ".blend":
        raw_bytes = path.read_bytes()
        bl = deep_parse_blend(raw_bytes, rel_name)
        summary = (
            f"Blender {rel_name}: valid={bl.get('valid_blender_header')}, ver={bl.get('blender_version')}, "
            f"datablocks={bl.get('object_datablocks', [])[:15]}"
        )
        return ParsedEngineeringFile(path=str(path), kind="blend", text_summary=summary, structured=bl, bim_elements=bl.get("bim_elements", []))

    if suffix == ".fbx":
        raw_bytes = path.read_bytes()
        fbx = deep_parse_fbx(raw_bytes, rel_name)
        summary = f"FBX ({fbx.get('encoding')}) {rel_name}: models={fbx.get('models', [])[:15]}"
        return ParsedEngineeringFile(path=str(path), kind="fbx", text_summary=summary, structured=fbx, bim_elements=fbx.get("bim_elements", []))

    if suffix in (".usd", ".usda", ".usdc"):
        raw_bytes = path.read_bytes()
        usd = deep_parse_usd(raw_bytes, rel_name)
        summary = f"OpenUSD {rel_name}: prims={usd.get('prims', [])[:15]}, elements={len(usd.get('bim_elements', []))}"
        return ParsedEngineeringFile(path=str(path), kind="usd", text_summary=summary, structured=usd, bim_elements=usd.get("bim_elements", []))

    if suffix in (".uasset", ".umap"):
        raw_bytes = path.read_bytes()
        ua = deep_parse_unreal_uasset(raw_bytes, rel_name)
        summary = f"Unreal Package {rel_name}: valid={ua.get('valid_unreal_package')}, paths={ua.get('package_paths', [])[:12]}"
        return ParsedEngineeringFile(path=str(path), kind=suffix.lstrip("."), text_summary=summary, structured=ua, bim_elements=ua.get("bim_elements", []))

    raw_text = read_text_auto(path)

    if suffix == ".gltf":
        gltf = deep_parse_gltf_json(raw_text, rel_name)
        return ParsedEngineeringFile(path=str(path), kind="gltf", text_summary=f"GLTF {rel_name}: elements={len(gltf.get('bim_elements', []))}", structured=gltf, bim_elements=gltf.get("bim_elements", []))

    if suffix == ".dae":
        dae = deep_parse_dae(raw_text, rel_name)
        return ParsedEngineeringFile(path=str(path), kind="dae", text_summary=f"Collada DAE {rel_name}: elements={len(dae.get('bim_elements', []))}", structured=dae, bim_elements=dae.get("bim_elements", []))

    if suffix == ".t3d":
        t3d = deep_parse_unreal_t3d(raw_text, rel_name)
        return ParsedEngineeringFile(path=str(path), kind="t3d", text_summary=f"Unreal T3D {rel_name}: actors={t3d.get('actors', [])[:15]}", structured=t3d, bim_elements=t3d.get("bim_elements", []))

    if suffix == ".udatasmith":
        dsm = deep_parse_udatasmith(raw_text, rel_name)
        return ParsedEngineeringFile(path=str(path), kind="udatasmith", text_summary=f"Unreal Datasmith {rel_name}: elements={len(dsm.get('bim_elements', []))}", structured=dsm, bim_elements=dsm.get("bim_elements", []))

    if suffix == ".dxf":
        dxf = deep_parse_dxf(raw_text, rel_name)
        summary = (
            f"DXF {rel_name}: layers={dxf['layers']}, entities={dxf['entity_counts']}, "
            f"codes={dxf['codes_detected']}, callouts={dxf['callouts'][:20]}"
        )
        return ParsedEngineeringFile(
            path=str(path),
            kind="dxf",
            text_summary=summary,
            structured=dxf,
            bim_elements=dxf.get("bim_elements", []),
        )

    if suffix in (".ifc", ".step", ".stp"):
        ifc = deep_parse_ifc_step(raw_text, rel_name)
        kind = "ifc" if suffix == ".ifc" else "step"
        summary = (
            f"{ifc['schema']} {rel_name} (scale={ifc['length_unit_scale_m']}m): counts={ifc['entity_counts']}, "
            f"elements={len(ifc['elements'])}, clashes={ifc['clash_report'].get('hard_clash_count', 0)}"
        )
        return ParsedEngineeringFile(
            path=str(path),
            kind=kind,
            text_summary=summary,
            structured=ifc,
            bim_elements=ifc.get("bim_elements", []),
        )

    if suffix == ".obj":
        obj = deep_parse_obj(raw_text, rel_name)
        summary = (
            f"OBJ {rel_name}: verts={obj['vertex_count']}, faces={obj['face_count']}, groups={obj['groups']}"
        )
        return ParsedEngineeringFile(
            path=str(path),
            kind="obj",
            text_summary=summary,
            structured=obj,
            bim_elements=obj.get("bim_elements", []),
        )

    if suffix == ".sculta":
        sc = deep_parse_sculta_source(raw_text, rel_name)
        summary = (
            f"Sculta-Pipe {rel_name}: parts={sc['named_parts']}, syntax_clean={sc['syntax_clean']}, "
            f"clears={sc['clearance_checks']}, cuts={sc['boolean_cuts']}\n{raw_text[:2000]}"
        )
        return ParsedEngineeringFile(
            path=str(path),
            kind="sculta",
            text_summary=summary,
            structured=sc,
        )

    if suffix == ".json":
        try:
            obj = json.loads(raw_text)
            bim = obj.get("elements", []) if isinstance(obj, dict) and isinstance(obj.get("elements"), list) else []
            pretty = json.dumps(obj, indent=2)[:max_chars]
            st = obj if isinstance(obj, dict) else {"items": obj}
            if isinstance(st, dict):
                st = {**st, **_extract_doc_signals(raw_text[:max_chars])}
            return ParsedEngineeringFile(
                path=str(path),
                kind="json",
                text_summary=pretty,
                structured=st,
                bim_elements=bim,
            )
        except Exception:
            pass

    if suffix == ".csv":
        rows = list(csv.reader(io.StringIO(raw_text)))
        preview = "\n".join(", ".join(r) for r in rows[:80])
        st = {"row_count": len(rows), "headers": rows[0] if rows else [], **_extract_doc_signals(preview)}
        return ParsedEngineeringFile(
            path=str(path),
            kind="csv",
            text_summary=preview[:max_chars],
            structured=st,
        )

    if suffix in (".yaml", ".yml"):
        try:
            import yaml

            parsed = yaml.safe_load(raw_text)
            st = parsed if isinstance(parsed, dict) else {"data": parsed}
            return ParsedEngineeringFile(
                path=str(path),
                kind="yaml",
                text_summary=raw_text[:max_chars],
                structured=st,
            )
        except Exception:
            pass

    return ParsedEngineeringFile(
        path=str(path),
        kind=suffix.lstrip(".") or "text",
        text_summary=raw_text[:max_chars],
        structured=_extract_doc_signals(raw_text[:max_chars]),
    )
