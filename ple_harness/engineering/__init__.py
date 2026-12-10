"""Engineering parsers, quantitative solvers, and pre-submission verifiers."""

from .cad_agent import ScultaBuilderAgent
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
    check_footing_bearing_and_settlement,
    convert_unit,
    detect_3d_clashes,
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
    "check_footing_bearing_and_settlement",
    "convert_unit",
    "detect_3d_clashes",
    "parse_dxf_ascii",
    "parse_engineering_file",
    "parse_ifc_step",
    "parse_sculta_diagnostics",
    "read_text_auto",
    "simulate_physics_steps",
]
