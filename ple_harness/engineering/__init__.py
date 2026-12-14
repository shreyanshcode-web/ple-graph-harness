"""Engineering parsers, quantitative solvers, and pre-submission verifiers."""

from .cad_agent import ScultaBuilderAgent
from .cad_understanding import (
    deep_parse_dxf,
    deep_parse_glb,
    deep_parse_ifc_step,
    deep_parse_obj,
    deep_parse_sculta_source,
    deep_parse_stl,
    encode_cad_context_for_model,
    extract_cad_state_features,
)
from .parsers import ParsedEngineeringFile, parse_dxf_ascii, parse_engineering_file, parse_ifc_step, read_text_auto
from .physics_sim import ENVIRONMENT_PRESETS, MATERIAL_DENSITIES_KG_M3, simulate_physics_steps
from .sculta_engine import (
    SCULTA_DISCIPLINE_TEMPLATES,
    ScultaRunResult,
    ScultaSandboxRunner,
    parse_sculta_diagnostics,
)
from .solvers import (
    BIMBoxElement,
    check_cooling_tower_npv,
    check_diaphragm_and_shear_wall,
    check_footing_bearing_and_settlement,
    check_lv_cable_sizing_and_vdrop,
    check_spillway_hydraulics,
    convert_unit,
    design_civil_site_and_wetland_layout,
    design_roof_deck_and_joists,
    detect_3d_clashes,
    export_elements_to_ifc4,
    optimize_cooling_tower_plant_lcc,
    optimize_footing_dimensions,
    size_lv_switchboard_and_feeders,
)
from .verifier import AuditIssue, EngineeringVerifier, VerificationReport

__all__ = [
    "AuditIssue",
    "BIMBoxElement",
    "ENVIRONMENT_PRESETS",
    "EngineeringVerifier",
    "MATERIAL_DENSITIES_KG_M3",
    "ParsedEngineeringFile",
    "SCULTA_DISCIPLINE_TEMPLATES",
    "ScultaBuilderAgent",
    "ScultaRunResult",
    "ScultaSandboxRunner",
    "VerificationReport",
    "check_cooling_tower_npv",
    "check_diaphragm_and_shear_wall",
    "check_footing_bearing_and_settlement",
    "check_lv_cable_sizing_and_vdrop",
    "check_spillway_hydraulics",
    "convert_unit",
    "deep_parse_dxf",
    "deep_parse_glb",
    "deep_parse_ifc_step",
    "deep_parse_obj",
    "deep_parse_sculta_source",
    "deep_parse_stl",
    "design_civil_site_and_wetland_layout",
    "design_roof_deck_and_joists",
    "detect_3d_clashes",
    "encode_cad_context_for_model",
    "export_elements_to_ifc4",
    "extract_cad_state_features",
    "optimize_cooling_tower_plant_lcc",
    "optimize_footing_dimensions",
    "parse_dxf_ascii",
    "parse_engineering_file",
    "parse_ifc_step",
    "parse_sculta_diagnostics",
    "read_text_auto",
    "simulate_physics_steps",
    "size_lv_switchboard_and_feeders",
]
