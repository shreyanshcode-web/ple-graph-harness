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


def build_cad_rl_training_corpus(*, count: int = 120, seed: int = 42) -> List[Dict[str, Any]]:
    """Generate balanced multi-discipline CAD/BIM RL training scenarios."""
    rng = random.Random(seed)
    builders = (
        _make_mep_clash_scenario,
        _make_flood_pump_scenario,
        _make_seismic_tower_scenario,
        _make_electrical_unit_scenario,
        _make_sculta_mesh_scenario,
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
