"""Synthetic + Multi-Format CAD/BIM Corpus Generator for Kaggle RL (GRPO) & Local Policy Training."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List

CANONICAL_ACTIONS: List[str] = [
    "reroute_below_soffit",
    "elevate_on_flood_plinth",
    "add_seismic_isolators",
    "upsize_structural_member",
    "boolean_cut_penetration",
    "verify_code_and_units",
    "compile_sculta_watertight",
    "direct_solver_finalize",
]


def _make_mep_clash_scenario(idx: int, rng: random.Random) -> Dict[str, Any]:
    beam_soffit = round(rng.uniform(3.2, 3.8), 2)
    duct_min_y = round(beam_soffit - 0.15, 2)
    duct_max_y = round(duct_min_y + 0.35, 2)
    objs = [
        {
            "id": f"BEAM_{idx}",
            "name": f"W18x40 Steel Beam #{idx}",
            "shape": "ibeam",
            "discipline": "structural",
            "category": "beam",
            "material_type": "steel",
            "body_type": "static",
            "min_xyz": [5.8, beam_soffit, 0.0],
            "max_xyz": [6.1, beam_soffit + 0.45, 6.0],
            "code_ref": "AISC 360",
        },
        {
            "id": f"DUCT_{idx}",
            "name": f"Main Supply Duct #{idx}",
            "shape": "box",
            "discipline": "mechanical",
            "category": "duct",
            "material_type": "aluminum",
            "body_type": "static",
            "min_xyz": [0.5, duct_min_y, 2.2],
            "max_xyz": [11.0, duct_max_y, 2.9],
            "code_ref": "ASHRAE 90.1",
        },
    ]
    return {
        "task_id": f"ple-cad-mep-clash-{idx}",
        "discipline": "mechanical",
        "environment": "earth",
        "optimal_action": "reroute_below_soffit",
        "cad_formats": ["ifc", "dxf"],
        "units_detected": ["m", "mm"] if idx % 3 == 0 else ["m"],
        "codes_detected": ["AISC 360", "ASHRAE 90.1"],
        "prompt": (
            f"DXF/IFC4 Task {idx}: Supply Duct intersects W18x40 steel beam soffit at Y={beam_soffit}m "
            f"(duct span Y={duct_min_y}..{duct_max_y}m). Reroute duct cleanly below soffit with >=0.08m clearance "
            "and emit valid Sculta-Pipe Z-up script + canonical JSON objects."
        ),
        "objects": objs,
        "reference_fix": {"target_id": f"DUCT_{idx}", "new_max_y": round(beam_soffit - 0.08, 3)},
    }


def _make_flood_pump_scenario(idx: int, rng: random.Random) -> Dict[str, Any]:
    pump_y = round(rng.uniform(0.0, 0.6), 2)
    objs = [
        {
            "id": f"PUMP_{idx}",
            "name": f"Chilled-Water Pump Skid #{idx}",
            "shape": "box",
            "discipline": "mechanical",
            "category": "pump",
            "material_type": "steel",
            "body_type": "dynamic",
            "min_xyz": [2.0, pump_y, 2.0],
            "max_xyz": [3.6, pump_y + 1.1, 3.2],
            "code_ref": "ASHRAE 90.1",
        }
    ]
    return {
        "task_id": f"ple-cad-flood-{idx}",
        "discipline": "mechanical",
        "environment": "flood",
        "optimal_action": "elevate_on_flood_plinth",
        "cad_formats": ["stl", "sculta"],
        "units_detected": ["m", "GPM"],
        "codes_detected": ["ASHRAE 90.1", "ASCE 7"],
        "prompt": (
            f"Flood Basin Task {idx}: Water surface at Y=1.80m submerges Chilled-Water Pump Skid at Y={pump_y}m. "
            "Design a concrete equipment plinth elevating pump base above +1.95m with stable bearing pressure."
        ),
        "objects": objs,
        "reference_fix": {"plinth_top_y": 1.95},
    }


def _make_seismic_tower_scenario(idx: int, rng: random.Random) -> Dict[str, Any]:
    objs = [
        {
            "id": f"TOWER_{idx}",
            "name": f"Cooling Tower Cell #{idx}",
            "shape": "cooling_tower",
            "discipline": "mechanical",
            "category": "equipment",
            "material_type": "steel",
            "body_type": "dynamic",
            "min_xyz": [8.0, 0.0, 3.0],
            "max_xyz": [10.4, 3.6, 5.4],
            "code_ref": "ASCE 7",
        }
    ]
    return {
        "task_id": f"ple-cad-seismic-{idx}",
        "discipline": "structural",
        "environment": "seismic",
        "optimal_action": "add_seismic_isolators",
        "cad_formats": ["ifc", "glb"],
        "units_detected": ["m", "kN"],
        "codes_detected": ["ASCE 7", "ACI 318"],
        "prompt": (
            f"Seismic Isolation Task {idx}: Cooling tower under 0.65g lateral ASCE 7 excitation requires "
            "4 helical spring isolators and mat foundation pad with zero overturn and verified Sculta watertight mesh."
        ),
        "objects": objs,
        "reference_fix": {"add_isolators": 4},
    }


def _make_electrical_unit_scenario(idx: int, rng: random.Random) -> Dict[str, Any]:
    objs = [
        {
            "id": f"BUS_{idx}",
            "name": f"480V Feeder Busway #{idx}",
            "shape": "box",
            "discipline": "electrical",
            "category": "panel",
            "material_type": "copper",
            "body_type": "static",
            "min_xyz": [0.8, 3.05, 4.6],
            "max_xyz": [10.8, 3.25, 4.9],
            "code_ref": "NEC 210.19",
        }
    ]
    return {
        "task_id": f"ple-cad-elec-unit-{idx}",
        "discipline": "electrical",
        "environment": "earth",
        "optimal_action": "verify_code_and_units",
        "cad_formats": ["dxf", "pdf"],
        "units_detected": ["ft", "m", "kV"],
        "codes_detected": ["NEC 210.19", "IEEE C57"],
        "revision_tags": ["Rev B SUPERSEDED by Addendum 2"],
        "prompt": (
            f"Electrical / Mixed-Unit CAD Task {idx}: Sheet E-301 lists 480V feeder run 145 ft alongside metric DXF grid (mm) "
            "with Rev B marked superseded by Addendum 2. Reconcile governing unit conversion & verify NEC 210.19 compliance."
        ),
        "objects": objs,
        "reference_fix": {"verify_units": True},
    }


def _make_sculta_mesh_scenario(idx: int, rng: random.Random) -> Dict[str, Any]:
    objs = [
        {
            "id": f"GEAR_BAY_{idx}",
            "name": f"Transmission Gear Pair #{idx}",
            "shape": "gear",
            "discipline": "mechanical",
            "category": "gear",
            "material_type": "steel",
            "body_type": "dynamic",
            "min_xyz": [3.0, 0.5, 2.0],
            "max_xyz": [4.4, 1.0, 3.4],
            "code_ref": "AGMA 2001",
        }
    ]
    return {
        "task_id": f"ple-cad-sculta-{idx}",
        "discipline": "mechanical",
        "environment": "earth",
        "optimal_action": "compile_sculta_watertight",
        "cad_formats": ["sculta", "stl", "obj"],
        "units_detected": ["m", "MPa"],
        "codes_detected": ["ASME Y14.5"],
        "prompt": (
            f"Sculta Parametric CAD Task {idx}: Synthesize a watertight mating gear-and-housing assembly "
            "using Sculta-Pipe Z-up (`gear`, `pipe`, `clearance`) verifying NM=0, B=0 and clash-free bounds."
        ),
        "objects": objs,
        "reference_fix": {"watertight": True},
    }


def _make_roof_deck_scenario(idx: int, rng: random.Random) -> Dict[str, Any]:
    span_m = round(rng.uniform(10.0, 15.0), 1)
    objs = [
        {
            "id": f"ROOF_DECK_{idx}",
            "name": f"Steel Roof Deck & Joists #{idx}",
            "shape": "truss",
            "discipline": "structural",
            "category": "beam",
            "material_type": "steel",
            "body_type": "static",
            "min_xyz": [0.0, 4.0, 0.0],
            "max_xyz": [span_m, 4.7, 24.0],
            "code_ref": "ASCE 7 / SDI / SJI",
        }
    ]
    return {
        "task_id": f"ple-cad-roof-deck-{idx}",
        "discipline": "structural",
        "environment": "wind_tunnel" if idx % 2 == 0 else "seismic",
        "optimal_action": "upsize_structural_member",
        "cad_formats": ["dxf", "ifc", "pdf"],
        "units_detected": ["kPa", "kN/m", "m"],
        "codes_detected": ["ASCE 7", "AISC 360", "SDI", "SJI"],
        "prompt": (
            f"Roof Deck Design Task {idx}: Select SDI steel roof deck & SJI K-series joists for gravity, "
            f"parapet snow drift, and lateral diaphragm shear over span {span_m}m."
        ),
        "objects": objs,
        "reference_fix": {"verify_snow_drift_and_shear": True},
    }


def _make_civil_site_scenario(idx: int, rng: random.Random) -> Dict[str, Any]:
    objs = [
        {
            "id": f"SITE_BLDG_{idx}",
            "name": f"Campus Building Pad #{idx}",
            "shape": "box",
            "discipline": "civil",
            "category": "footing",
            "material_type": "concrete",
            "body_type": "static",
            "min_xyz": [82.0, 0.0, 12.0],
            "max_xyz": [114.0, 9.5, 34.0],
            "code_ref": "IBC 2024 / ISO 16739 IFC4",
        }
    ]
    return {
        "task_id": f"ple-cad-civil-site-{idx}",
        "discipline": "civil",
        "environment": "flood",
        "optimal_action": "elevate_on_flood_plinth",
        "cad_formats": ["ifc", "dxf", "json"],
        "units_detected": ["m", "m3"],
        "codes_detected": ["ASCE 24", "IBC 2024", "Clean Water Act"],
        "prompt": (
            f"Site Design Task {idx}: Campus & 15.24m wetland buffer layout (IFC4) with cut/fill earthwork grading "
            "and clash-free stormwater/potable utility trenches."
        ),
        "objects": objs,
        "reference_fix": {"wetland_encroachment": False, "export_ifc": True},
    }


def _make_lv_feeder_scenario(idx: int, rng: random.Random) -> Dict[str, Any]:
    objs = [
        {
            "id": f"SWBD_LV_{idx}",
            "name": f"Main Switchboard 32-Feeder Rack #{idx}",
            "shape": "box",
            "discipline": "electrical",
            "category": "panel",
            "material_type": "copper",
            "body_type": "static",
            "min_xyz": [1.0, 0.0, 1.0],
            "max_xyz": [4.2, 2.3, 2.2],
            "code_ref": "NEC 210.19 / 310.16",
        }
    ]
    return {
        "task_id": f"ple-cad-lv-feeders-{idx}",
        "discipline": "electrical",
        "environment": "earth",
        "optimal_action": "verify_code_and_units",
        "cad_formats": ["csv", "dxf", "pdf"],
        "units_detected": ["A", "V", "ft", "m"],
        "codes_detected": ["NEC 210.19", "NEC 310.16"],
        "prompt": (
            f"LV Cable Sizing Task {idx}: Design switchboard and feeder layout for 32 feeders & branch circuits "
            "satisfying 125% continuous ampacity and <=3%/<=5% voltage-drop limits."
        ),
        "objects": objs,
        "reference_fix": {"circuits": 32, "max_combined_vdrop_pct": 5.0},
    }


def _make_cooling_tower_lcc_scenario(idx: int, rng: random.Random) -> Dict[str, Any]:
    objs = [
        {
            "id": f"CT_PLANT_{idx}",
            "name": f"N+1 VFD Cooling-Tower Cell Array #{idx}",
            "shape": "cooling_tower",
            "discipline": "mechanical",
            "category": "equipment",
            "material_type": "steel",
            "body_type": "static",
            "min_xyz": [2.0, 0.0, 3.0],
            "max_xyz": [5.2, 4.4, 6.2],
            "code_ref": "ASHRAE 90.1 / CTI STD-201",
        }
    ]
    return {
        "task_id": f"ple-cad-cooling-lcc-{idx}",
        "discipline": "mechanical",
        "environment": "earth",
        "optimal_action": "direct_solver_finalize",
        "cad_formats": ["csv", "json", "ifc"],
        "units_detected": ["kW", "C", "m3", "usd"],
        "codes_detected": ["ASHRAE 90.1", "CTI STD-201"],
        "prompt": (
            f"Cooling-Tower LCC Task {idx}: Optimize heat-rejection plant N+1 capacity, wet-bulb approach, "
            "fan/pump energy & makeup water over 25-yr life-cycle cost."
        ),
        "objects": objs,
        "reference_fix": {"horizon_years": 25, "n_plus_1": True},
    }


def build_cad_rl_training_corpus(*, count: int = 120, seed: int = 42) -> List[Dict[str, Any]]:
    """Generate balanced multi-discipline CAD/BIM + 4-benchmark RL training scenarios."""
    rng = random.Random(seed)
    builders = (
        _make_mep_clash_scenario,
        _make_flood_pump_scenario,
        _make_seismic_tower_scenario,
        _make_electrical_unit_scenario,
        _make_sculta_mesh_scenario,
        _make_roof_deck_scenario,
        _make_civil_site_scenario,
        _make_lv_feeder_scenario,
        _make_cooling_tower_lcc_scenario,
    )
    records: List[Dict[str, Any]] = []
    for idx in range(count):
        fn = builders[idx % len(builders)]
        records.append(fn(idx, rng))
    return records


def export_corpus_jsonl(output_path: Path, *, count: int = 200, seed: int = 42) -> Path:
    """Write CAD RL corpus as UTF-8 JSONL ready for Kaggle Datasets upload."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = build_cad_rl_training_corpus(count=count, seed=seed)
    with output_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return output_path
