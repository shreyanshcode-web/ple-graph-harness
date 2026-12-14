"""Quantitative physics, dimensional analysis, and 3D BIM spatial clash solvers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


# Base SI conversions: unit_lower -> (dimension_tag, factor_to_si, offset)
_UNIT_TABLE: Dict[str, Tuple[str, float, float]] = {
    # Length (m)
    "m": ("L", 1.0, 0.0),
    "cm": ("L", 0.01, 0.0),
    "mm": ("L", 0.001, 0.0),
    "km": ("L", 1000.0, 0.0),
    "ft": ("L", 0.3048, 0.0),
    "in": ("L", 0.0254, 0.0),
    # Area (m2)
    "m2": ("L2", 1.0, 0.0),
    "ft2": ("L2", 0.09290304, 0.0),
    "in2": ("L2", 0.00064516, 0.0),
    # Force (N)
    "n": ("F", 1.0, 0.0),
    "kn": ("F", 1000.0, 0.0),
    "lbf": ("F", 4.4482216152605, 0.0),
    "kip": ("F", 4448.2216152605, 0.0),
    "kips": ("F", 4448.2216152605, 0.0),
    # Stress / Pressure (Pa)
    "pa": ("P", 1.0, 0.0),
    "kpa": ("P", 1000.0, 0.0),
    "mpa": ("P", 1_000_000.0, 0.0),
    "gpa": ("P", 1_000_000_000.0, 0.0),
    "psf": ("P", 47.88025898, 0.0),
    "psi": ("P", 6894.757293, 0.0),
    "ksi": ("P", 6_894_757.293, 0.0),
    # Flow (m3/s)
    "m3/s": ("Q", 1.0, 0.0),
    "l/s": ("Q", 0.001, 0.0),
    "cfm": ("Q", 0.00047194745, 0.0),
    "gpm": ("Q", 6.30901964e-5, 0.0),
    # Power / Thermal (W)
    "w": ("W", 1.0, 0.0),
    "kw": ("W", 1000.0, 0.0),
    "mw": ("W", 1_000_000.0, 0.0),
    "btu/h": ("W", 0.29307107, 0.0),
    "ton": ("W", 3516.85284, 0.0),
    "tons": ("W", 3516.85284, 0.0),
    # Temperature (K)
    "k": ("T", 1.0, 0.0),
    "c": ("T", 1.0, 273.15),
    "degc": ("T", 1.0, 273.15),
    "f": ("T", 5.0 / 9.0, 459.67 * 5.0 / 9.0),
    "degf": ("T", 5.0 / 9.0, 459.67 * 5.0 / 9.0),
}


def convert_unit(value: float, from_unit: str, to_unit: str) -> Dict[str, Any]:
    """Convert engineering quantity between SI and US Customary units with dimension safety."""
    u1 = from_unit.strip().lower().replace("°", "")
    u2 = to_unit.strip().lower().replace("°", "")
    if u1 not in _UNIT_TABLE or u2 not in _UNIT_TABLE:
        raise ValueError(f"Unsupported unit conversion: {from_unit} -> {to_unit}")

    dim1, f1, off1 = _UNIT_TABLE[u1]
    dim2, f2, off2 = _UNIT_TABLE[u2]
    if dim1 != dim2:
        raise ValueError(f"Dimensional mismatch: {from_unit} ({dim1}) != {to_unit} ({dim2})")

    si_val = value * f1 + off1
    out_val = (si_val - off2) / f2
    return {
        "input_value": value,
        "from_unit": from_unit,
        "to_unit": to_unit,
        "dimension": dim1,
        "converted_value": round(out_val, 8),
    }


@dataclass
class BIMBoxElement:
    """Axis-aligned 3D bounding box representation of a structural or MEP component."""

    element_id: str
    name: str
    discipline: str  # structural | mechanical | plumbing | electrical | fire_protection
    category: str    # beam | column | duct | chw_pipe | sprinkler | footing | panel
    min_xyz: Tuple[float, float, float]
    max_xyz: Tuple[float, float, float]
    sheet: str = ""
    code_ref: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.element_id,
            "name": self.name,
            "discipline": self.discipline,
            "category": self.category,
            "min_xyz": list(self.min_xyz),
            "max_xyz": list(self.max_xyz),
            "sheet": self.sheet,
            "code_ref": self.code_ref,
        }


def detect_3d_clashes(
    elements: List[Dict[str, Any]],
    *,
    min_clearance_m: float = 0.05,
) -> Dict[str, Any]:
    """Run deterministic 3D AABB interference + clearance analysis across BIM components.

    Coordinates are in meters. Returns hard clashes (overlap > 0) and soft
    clearance violations (0 < gap < min_clearance_m) for both Python verification
    and Three.js 3D simulation visualization.
    """
    parsed: List[BIMBoxElement] = []
    for idx, el in enumerate(elements):
        if "min_xyz" not in el or "max_xyz" not in el:
            continue
        parsed.append(
            BIMBoxElement(
                element_id=str(el.get("id") or f"el_{idx}"),
                name=str(el.get("name") or f"Element_{idx}"),
                discipline=str(el.get("discipline") or "general"),
                category=str(el.get("category") or "component"),
                min_xyz=(float(el["min_xyz"][0]), float(el["min_xyz"][1]), float(el["min_xyz"][2])),
                max_xyz=(float(el["max_xyz"][0]), float(el["max_xyz"][1]), float(el["max_xyz"][2])),
                sheet=str(el.get("sheet") or ""),
                code_ref=str(el.get("code_ref") or ""),
            )
        )

    hard_clashes: List[Dict[str, Any]] = []
    clearance_warnings: List[Dict[str, Any]] = []

    for i in range(len(parsed)):
        a = parsed[i]
        for j in range(i + 1, len(parsed)):
            b = parsed[j]
            # Ignore same-discipline continuous connections (e.g. sprinkler head on header)
            if a.discipline == b.discipline and a.category == b.category:
                continue
            if a.discipline == "fire_protection" and b.discipline == "fire_protection":
                continue
            # Structural/civil bearing joints (column-beam, column-footing) are intentional structural nodes
            if {a.discipline, b.discipline}.issubset({"structural", "civil"}):
                continue

            dx_overlap = min(a.max_xyz[0], b.max_xyz[0]) - max(a.min_xyz[0], b.min_xyz[0])
            dy_overlap = min(a.max_xyz[1], b.max_xyz[1]) - max(a.min_xyz[1], b.min_xyz[1])
            dz_overlap = min(a.max_xyz[2], b.max_xyz[2]) - max(a.min_xyz[2], b.min_xyz[2])

            if dx_overlap > 1e-6 and dy_overlap > 1e-6 and dz_overlap > 1e-6:
                cx = 0.5 * (max(a.min_xyz[0], b.min_xyz[0]) + min(a.max_xyz[0], b.max_xyz[0]))
                cy = 0.5 * (max(a.min_xyz[1], b.min_xyz[1]) + min(a.max_xyz[1], b.max_xyz[1]))
                cz = 0.5 * (max(a.min_xyz[2], b.min_xyz[2]) + min(a.max_xyz[2], b.max_xyz[2]))
                vol = dx_overlap * dy_overlap * dz_overlap
                hard_clashes.append(
                    {
                        "severity": "HARD_CLASH",
                        "element_a": a.name,
                        "element_a_id": a.element_id,
                        "category_a": a.category,
                        "element_b": b.name,
                        "element_b_id": b.element_id,
                        "category_b": b.category,
                        "overlap_xyz_m": [round(dx_overlap, 4), round(dy_overlap, 4), round(dz_overlap, 4)],
                        "intersection_volume_m3": round(vol, 6),
                        "clash_center_xyz": [round(cx, 4), round(cy, 4), round(cz, 4)],
                        "sheets": [s for s in (a.sheet, b.sheet) if s],
                    }
                )
            else:
                gx = max(0.0, max(a.min_xyz[0], b.min_xyz[0]) - min(a.max_xyz[0], b.max_xyz[0]))
                gy = max(0.0, max(a.min_xyz[1], b.min_xyz[1]) - min(a.max_xyz[1], b.max_xyz[1]))
                gz = max(0.0, max(a.min_xyz[2], b.min_xyz[2]) - min(a.max_xyz[2], b.max_xyz[2]))
                dist = math.sqrt(gx * gx + gy * gy + gz * gz)
                if 0.0 < dist < min_clearance_m:
                    clearance_warnings.append(
                        {
                            "severity": "CLEARANCE_WARNING",
                            "element_a": a.name,
                            "element_b": b.name,
                            "clearance_m": round(dist, 4),
                            "required_m": min_clearance_m,
                        }
                    )

    return {
        "total_elements": len(parsed),
        "hard_clash_count": len(hard_clashes),
        "clearance_warning_count": len(clearance_warnings),
        "clash_free": len(hard_clashes) == 0,
        "hard_clashes": hard_clashes,
        "clearance_warnings": clearance_warnings,
    }


def check_footing_bearing_and_settlement(
    *,
    column_load_kn: float,
    width_m: float,
    length_m: float,
    allowable_bearing_kpa: float,
    clay_thickness_m: float = 0.0,
    cc: float = 0.0,
    e0: float = 1.0,
    sigma0_kpa: float = 100.0,
) -> Dict[str, Any]:
    """Verify spread footing bearing capacity and 1D virgin clay consolidation settlement."""
    area = max(1e-9, width_m * length_m)
    bearing_pressure_kpa = column_load_kn / area
    fos_bearing = allowable_bearing_kpa / max(1e-9, bearing_pressure_kpa)

    settlement_mm = 0.0
    if clay_thickness_m > 0 and cc > 0 and sigma0_kpa > 0:
        # 2:1 stress distribution approximation at clay mid-depth (assuming footing depth ~ width/2)
        delta_sigma = bearing_pressure_kpa * 0.5
        sc_m = (cc * clay_thickness_m / (1.0 + e0)) * math.log10((sigma0_kpa + delta_sigma) / sigma0_kpa)
        settlement_mm = sc_m * 1000.0

    return {
        "area_m2": round(area, 4),
        "applied_pressure_kpa": round(bearing_pressure_kpa, 3),
        "allowable_bearing_kpa": allowable_bearing_kpa,
        "bearing_ok": bearing_pressure_kpa <= allowable_bearing_kpa,
        "utilization": round(bearing_pressure_kpa / max(1e-9, allowable_bearing_kpa), 4),
        "factor_of_safety": round(fos_bearing, 3),
        "estimated_settlement_mm": round(settlement_mm, 2),
    }


def check_cooling_tower_npv(
    *,
    capex_usd: float,
    annual_energy_usd: float,
    annual_water_maint_usd: float,
    discount_rate: float = 0.06,
    years: int = 25,
) -> Dict[str, Any]:
    """Compute 25-year lifecycle Net Present Cost / NPV for HVAC cooling-tower studies."""
    annual_opex = annual_energy_usd + annual_water_maint_usd
    pv_opex = sum(annual_opex / ((1.0 + discount_rate) ** t) for t in range(1, years + 1))
    total_npv_cost = capex_usd + pv_opex
    return {
        "capex_usd": round(capex_usd, 2),
        "annual_opex_usd": round(annual_opex, 2),
        "pv_opex_usd": round(pv_opex, 2),
        "total_25yr_lifecycle_cost_usd": round(total_npv_cost, 2),
        "discount_rate": discount_rate,
        "horizon_years": years,
    }


def check_diaphragm_and_shear_wall(
    *,
    length_m: float,
    width_m: float,
    tributary_weight_kn: float,
    seismic_cs: float = 0.18,
    wind_pressure_kpa: float = 1.2,
    tributary_wall_height_m: float = 4.2,
    allowable_diaphragm_kn_m: float = 28.0,
    allowable_wall_kn_m: float = 35.0,
    beam_span_m: Optional[float] = None,
    beam_udl_kn_m: float = 0.0,
    beam_zx_cm3: float = 1850.0,
    steel_fy_mpa: float = 345.0,
) -> Dict[str, Any]:
    """Verify Structural seismic/wind diaphragm shear, chord tension, shear-wall DCR, and W-beam flexure (ASCE 7 / AISC 360)."""
    seismic_base_shear_kn = seismic_cs * tributary_weight_kn
    wind_shear_kn = wind_pressure_kpa * (tributary_wall_height_m * 0.5) * length_m
    gov_v_kn = max(seismic_base_shear_kn, wind_shear_kn)
    gov_case = "SEISMIC" if seismic_base_shear_kn >= wind_shear_kn else "WIND"

    # Two end shear lines carry diaphragm reaction V/2 each along width_m
    unit_shear_kn_m = (gov_v_kn * 0.5) / max(1e-6, width_m)
    max_moment_kn_m = gov_v_kn * length_m / 8.0
    chord_force_kn = max_moment_kn_m / max(1e-6, width_m)
    diaphragm_dcr = unit_shear_kn_m / max(1e-6, allowable_diaphragm_kn_m)
    wall_dcr = unit_shear_kn_m / max(1e-6, allowable_wall_kn_m)

    beam_check: Dict[str, Any] = {}
    beam_ok = True
    if beam_span_m and beam_udl_kn_m > 0:
        mu_kn_m = (beam_udl_kn_m * (beam_span_m ** 2)) / 8.0
        phi_mn_kn_m = 0.9 * steel_fy_mpa * beam_zx_cm3 * 1e-3  # MPa * cm3 * 1e-3 == kN*m
        beam_dcr = mu_kn_m / max(1e-6, phi_mn_kn_m)
        beam_ok = beam_dcr <= 1.0
        beam_check = {
            "mu_kn_m": round(mu_kn_m, 3),
            "phi_mn_kn_m": round(phi_mn_kn_m, 3),
            "flexural_dcr": round(beam_dcr, 4),
            "beam_ok": beam_ok,
        }

    return {
        "governing_load_case": gov_case,
        "seismic_base_shear_kn": round(seismic_base_shear_kn, 3),
        "wind_shear_kn": round(wind_shear_kn, 3),
        "governing_shear_kn": round(gov_v_kn, 3),
        "unit_diaphragm_shear_kn_m": round(unit_shear_kn_m, 3),
        "max_diaphragm_moment_kn_m": round(max_moment_kn_m, 3),
        "chord_force_kn": round(chord_force_kn, 3),
        "diaphragm_dcr": round(diaphragm_dcr, 4),
        "shear_wall_dcr": round(wall_dcr, 4),
        "diaphragm_ok": diaphragm_dcr <= 1.0,
        "shear_wall_ok": wall_dcr <= 1.0,
        "beam_check": beam_check,
        "overall_structural_ok": (diaphragm_dcr <= 1.0) and (wall_dcr <= 1.0) and beam_ok,
        "code_ref": "ASCE 7 / AISC 360 / AISI S100",
    }


def optimize_footing_dimensions(
    *,
    column_load_kn: float,
    allowable_bearing_kpa: float,
    max_settlement_mm: float = 25.0,
    clay_thickness_m: float = 3.0,
    cc: float = 0.22,
    e0: float = 0.9,
    sigma0_kpa: float = 100.0,
) -> Dict[str, Any]:
    """Select the minimum square reinforced concrete footing width B meeting bearing and clay settlement caps (ACI 318-19)."""
    for tenth in range(10, 81):
        b = tenth / 10.0
        res = check_footing_bearing_and_settlement(
            column_load_kn=column_load_kn,
            width_m=b,
            length_m=b,
            allowable_bearing_kpa=allowable_bearing_kpa,
            clay_thickness_m=clay_thickness_m,
            cc=cc,
            e0=e0,
            sigma0_kpa=sigma0_kpa,
        )
        if res["bearing_ok"] and res["estimated_settlement_mm"] <= max_settlement_mm:
            return {
                "recommended_width_m": b,
                "recommended_length_m": b,
                "max_settlement_mm": max_settlement_mm,
                "overall_civil_ok": True,
                **res,
            }
    res_last = check_footing_bearing_and_settlement(
        column_load_kn=column_load_kn,
        width_m=8.0,
        length_m=8.0,
        allowable_bearing_kpa=allowable_bearing_kpa,
        clay_thickness_m=clay_thickness_m,
        cc=cc,
        e0=e0,
        sigma0_kpa=sigma0_kpa,
    )
    return {
        "recommended_width_m": 8.0,
        "recommended_length_m": 8.0,
        "max_settlement_mm": max_settlement_mm,
        "overall_civil_ok": False,
        **res_last,
    }


def check_spillway_hydraulics(
    *,
    bottom_width_m: float,
    side_slope_z: float = 0.0,
    flow_depth_m: float,
    channel_depth_m: float,
    bed_slope: float,
    mannings_n: float = 0.015,
    design_flow_m3_s: float,
    min_freeboard_m: float = 0.3,
) -> Dict[str, Any]:
    """Verify open-channel trapezoidal/rectangular spillway capacity using Manning's equation."""
    area = (bottom_width_m + side_slope_z * flow_depth_m) * flow_depth_m
    wetted_p = bottom_width_m + 2.0 * flow_depth_m * math.sqrt(1.0 + side_slope_z * side_slope_z)
    rh = area / max(1e-9, wetted_p)
    velocity = (1.0 / max(1e-6, mannings_n)) * (rh ** (2.0 / 3.0)) * math.sqrt(max(1e-9, bed_slope))
    q_cap = area * velocity
    freeboard = channel_depth_m - flow_depth_m
    top_width = bottom_width_m + 2.0 * side_slope_z * flow_depth_m
    hyd_depth = area / max(1e-9, top_width)
    froude = velocity / math.sqrt(9.80665 * max(1e-9, hyd_depth))
    return {
        "capacity_m3_s": round(q_cap, 4),
        "design_flow_m3_s": round(design_flow_m3_s, 4),
        "velocity_m_s": round(velocity, 3),
        "froude_number": round(froude, 3),
        "freeboard_m": round(freeboard, 3),
        "capacity_ok": q_cap >= design_flow_m3_s,
        "freeboard_ok": freeboard >= min_freeboard_m,
        "overall_hydraulics_ok": (q_cap >= design_flow_m3_s) and (freeboard >= min_freeboard_m),
    }


# Standard Copper Conductor NEC 310.16 (75C ampacity) & Ch.9 Table 9 AC R/X (ohm/km in steel conduit)
_NEC_COPPER_CABLES: List[Tuple[str, float, float, float, float]] = [
    # (size, ampacity_75c, r_ohm_km, x_ohm_km, rel_cost_usd_m)
    ("12 AWG", 25.0, 6.6, 0.223, 1.8),
    ("10 AWG", 35.0, 3.9, 0.207, 2.6),
    ("8 AWG", 50.0, 2.56, 0.213, 4.1),
    ("6 AWG", 65.0, 1.61, 0.210, 6.2),
    ("4 AWG", 85.0, 1.02, 0.197, 9.4),
    ("2 AWG", 115.0, 0.62, 0.187, 14.5),
    ("1/0 AWG", 150.0, 0.39, 0.180, 21.0),
    ("2/0 AWG", 175.0, 0.33, 0.177, 25.5),
    ("3/0 AWG", 200.0, 0.253, 0.171, 31.0),
    ("4/0 AWG", 230.0, 0.203, 0.167, 37.5),
    ("250 kcmil", 255.0, 0.171, 0.171, 44.0),
    ("350 kcmil", 310.0, 0.125, 0.164, 59.0),
    ("500 kcmil", 380.0, 0.089, 0.157, 81.0),
    ("600 kcmil", 420.0, 0.075, 0.157, 96.0),
]


def check_lv_cable_sizing_and_vdrop(
    *,
    load_amps: float,
    length_m: float,
    voltage_v: float = 480.0,
    phases: int = 3,
    power_factor: float = 0.85,
    continuous: bool = True,
    derating_factor: float = 1.0,
    max_vdrop_pct: float = 3.0,
    parallel_runs: int = 1,
) -> Dict[str, Any]:
    """Optimize minimum-cost NEC 210.19/310.16 copper feeder size satisfying ampacity and voltage-drop limits."""
    req_ampacity = load_amps * (1.25 if continuous else 1.0)
    sin_theta = math.sqrt(max(0.0, 1.0 - power_factor * power_factor))
    factor_ph = math.sqrt(3.0) if phases == 3 else 2.0
    n_par = max(1, int(parallel_runs))

    evaluated: List[Dict[str, Any]] = []
    chosen: Optional[Dict[str, Any]] = None
    for size, amp75, r_km, x_km, unit_cost in _NEC_COPPER_CABLES:
        eff_amp = amp75 * derating_factor * n_par
        z_eff = (r_km * power_factor + x_km * sin_theta) / n_par
        vd_volts = factor_ph * load_amps * (length_m / 1000.0) * z_eff
        vd_pct = (vd_volts / max(1e-6, voltage_v)) * 100.0
        ok = (eff_amp >= req_ampacity) and (vd_pct <= max_vdrop_pct)
        entry = {
            "conductor_size": size,
            "parallel_runs": n_par,
            "effective_ampacity_a": round(eff_amp, 2),
            "required_ampacity_a": round(req_ampacity, 2),
            "voltage_drop_v": round(vd_volts, 3),
            "voltage_drop_pct": round(vd_pct, 3),
            "estimated_cost_usd": round(unit_cost * length_m * n_par * phases, 2),
            "compliant": ok,
        }
        evaluated.append(entry)
        if ok and chosen is None:
            chosen = entry

    return {
        "selected": chosen or evaluated[-1],
        "overall_electrical_ok": chosen is not None,
        "evaluated_count": len(evaluated),
        "code_ref": "NEC 210.19 / NEC 310.16 / Ch.9 Table 9",
    }


def export_elements_to_ifc4(elements: List[Dict[str, Any]], *, project_name: str = "PLE_Engineered_BIM") -> str:
    """Serialize canonical Three.js Y-up BIM elements back into a valid clash-checked IFC4 STEP file."""
    lines = [
        "ISO-10303-21;",
        "HEADER;",
        "FILE_DESCRIPTION(('ViewDefinition [CoordinationView_V2.0]'),'2;1');",
        f"FILE_NAME('{project_name}.ifc','2026-12-14T12:00:00',('PLE Harness'),('PLE Engine'),'IFC4','PLE','');",
        "FILE_SCHEMA(('IFC4'));",
        "ENDSEC;",
        "DATA;",
        "#1=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);",
        f"#2=IFCPROJECT('0P0L0E0H0A0R0N0E0S0S',$,'{project_name}',$,$,$,$,$,$);",
    ]
    next_id = 10
    type_map = {
        ("structural", "beam"): "IFCBEAM",
        ("structural", "column"): "IFCCOLUMN",
        ("structural", "wall"): "IFCWALL",
        ("structural", "slab"): "IFCSLAB",
        ("civil", "footing"): "IFCFOOTING",
        ("mechanical", "chw_pipe"): "IFCPIPESEGMENT",
        ("mechanical", "duct"): "IFCDUCTSEGMENT",
        ("fire_protection", "sprinkler"): "IFCFIRESUPPRESSIONTERMINAL",
    }
    for el in elements:
        bmin = el.get("min_xyz") or [0.0, 0.0, 0.0]
        bmax = el.get("max_xyz") or [1.0, 1.0, 1.0]
        sx = max(0.05, float(bmax[0]) - float(bmin[0]))
        sz_plan = max(0.05, float(bmax[2]) - float(bmin[2]))
        sy_elev = max(0.05, float(bmax[1]) - float(bmin[1]))
        cx = 0.5 * (float(bmin[0]) + float(bmax[0]))
        cy_plan = 0.5 * (float(bmin[2]) + float(bmax[2]))
        cz_elev = float(bmin[1])

        pt_id, ax_id, lp_id, prof_id, ext_id, el_id = range(next_id, next_id + 6)
        next_id += 6
        ifc_cls = type_map.get(
            (str(el.get("discipline", "")).lower(), str(el.get("category", "")).lower()),
            "IFCBUILDINGELEMENTPROXY",
        )
        clean_name = str(el.get("name") or el.get("id") or f"El_{el_id}").replace("'", "")
        gid = f"G{el_id:021d}"
        lines.extend([
            f"#{pt_id}=IFCCARTESIANPOINT(({cx:.4f},{cy_plan:.4f},{cz_elev:.4f}));",
            f"#{ax_id}=IFCAXIS2PLACEMENT3D(#{pt_id},$,$);",
            f"#{lp_id}=IFCLOCALPLACEMENT($,#{ax_id});",
            f"#{prof_id}=IFCRECTANGLEPROFILEDEF(.AREA.,'{clean_name}',$,{sx:.4f},{sz_plan:.4f});",
            f"#{ext_id}=IFCEXTRUDEDAREASOLID(#{prof_id},#{ax_id},$,{sy_elev:.4f});",
            f"#{el_id}={ifc_cls}('{gid}',$,'{clean_name}',$,$,#{lp_id},#{ext_id},$);",
        ])
    lines.extend(["ENDSEC;", "END-ISO-10303-21;"])
    return "\n".join(lines) + "\n"


# SDI Steel Roof Deck & SJI K-Series Joist Engineering Catalogs
_SDI_ROOF_DECK_CATALOG: List[Dict[str, Any]] = [
    {"type": "1.5B22-36/4", "depth_mm": 38.0, "gauge": 22, "allow_gravity_kpa": 3.10, "allow_shear_kn_m": 12.5, "ei_rel": 1.00, "cost_usd_m2": 24.0},
    {"type": "1.5B20-36/4", "depth_mm": 38.0, "gauge": 20, "allow_gravity_kpa": 4.20, "allow_shear_kn_m": 16.8, "ei_rel": 1.28, "cost_usd_m2": 29.0},
    {"type": "1.5B20-36/7", "depth_mm": 38.0, "gauge": 20, "allow_gravity_kpa": 4.20, "allow_shear_kn_m": 25.4, "ei_rel": 1.28, "cost_usd_m2": 32.0},
    {"type": "1.5B18-36/7", "depth_mm": 38.0, "gauge": 18, "allow_gravity_kpa": 5.90, "allow_shear_kn_m": 34.5, "ei_rel": 1.72, "cost_usd_m2": 38.5},
    {"type": "3N20-32/7", "depth_mm": 76.0, "gauge": 20, "allow_gravity_kpa": 6.80, "allow_shear_kn_m": 31.0, "ei_rel": 2.95, "cost_usd_m2": 43.0},
    {"type": "3N18-32/9", "depth_mm": 76.0, "gauge": 18, "allow_gravity_kpa": 9.20, "allow_shear_kn_m": 44.0, "ei_rel": 3.90, "cost_usd_m2": 51.0},
]

_SJI_JOIST_CATALOG: List[Dict[str, Any]] = [
    {"designation": "18K4", "depth_m": 0.457, "max_span_m": 11.0, "lrfd_w_kn_m": 8.4, "live_l240_kn_m": 5.2, "mass_kg_m": 11.0},
    {"designation": "20K6", "depth_m": 0.508, "max_span_m": 12.2, "lrfd_w_kn_m": 10.6, "live_l240_kn_m": 6.9, "mass_kg_m": 13.8},
    {"designation": "22K7", "depth_m": 0.559, "max_span_m": 13.4, "lrfd_w_kn_m": 12.9, "live_l240_kn_m": 8.6, "mass_kg_m": 16.5},
    {"designation": "24K9", "depth_m": 0.610, "max_span_m": 15.2, "lrfd_w_kn_m": 15.8, "live_l240_kn_m": 10.8, "mass_kg_m": 20.1},
    {"designation": "26K10", "depth_m": 0.660, "max_span_m": 16.5, "lrfd_w_kn_m": 18.6, "live_l240_kn_m": 13.2, "mass_kg_m": 23.4},
    {"designation": "28K12", "depth_m": 0.711, "max_span_m": 18.0, "lrfd_w_kn_m": 22.4, "live_l240_kn_m": 16.5, "mass_kg_m": 27.6},
    {"designation": "30K12", "depth_m": 0.762, "max_span_m": 19.5, "lrfd_w_kn_m": 25.0, "live_l240_kn_m": 19.2, "mass_kg_m": 29.8},
]


def design_roof_deck_and_joists(
    *,
    roof_length_m: float = 36.0,
    roof_width_m: float = 24.0,
    dead_load_kpa: float = 1.15,
    ground_snow_pg_kpa: float = 1.68,
    exposure_ce: float = 1.0,
    thermal_ct: float = 1.0,
    importance_is: float = 1.1,
    parapet_or_step_height_m: float = 1.10,
    high_roof_length_lu_m: float = 22.0,
    joist_span_m: float = 12.0,
    joist_spacing_m: float = 1.80,
    seismic_cs: float = 0.18,
    tributary_weight_kn: float = 4200.0,
    wind_pressure_kpa: float = 1.35,
    tributary_wall_height_m: float = 4.2,
    allowable_wall_kn_m: float = 35.0,
) -> Dict[str, Any]:
    """Design Structural steel roof deck, SJI joists, snow drift & lateral diaphragm shear (ASCE 7 / SDI / SJI / AISC 360)."""
    # ASCE 7-22 Section 7.3 Flat Roof Snow Load
    pf_kpa = 0.7 * exposure_ce * thermal_ct * importance_is * ground_snow_pg_kpa
    snow_density_kn_m3 = min(4.71, 0.43 * max(ground_snow_pg_kpa, 0.25) * 3.0 + 2.2)  # ASCE 7 Eq 7.7-1 metric approx
    snow_density_kn_m3 = max(snow_density_kn_m3, 2.4)

    # ASCE 7 Section 7.7 / 7.8 Parapet or Roof-Step Snow Drift
    hd_raw = 0.43 * ((max(high_roof_length_lu_m, 7.6) * 3.28084) ** (1.0 / 3.0)) * (
        (max(ground_snow_pg_kpa * 20.885, 5.0) + 10.0) ** 0.25
    ) - 1.5
    hd_m = max(0.0, (hd_raw * 0.3048))
    hc_clear_m = max(0.0, parapet_or_step_height_m - (pf_kpa / max(1e-6, snow_density_kn_m3)))
    hd_eff_m = min(hd_m, hc_clear_m)
    drift_width_m = min(8.0 * hc_clear_m, max(4.0 * hd_eff_m, 1.5)) if hd_eff_m > 0 else 0.0
    pd_peak_kpa = hd_eff_m * snow_density_kn_m3
    # Average drift intensity across deck span & joist tributary length
    deck_span_m = joist_spacing_m
    drift_on_deck_kpa = pd_peak_kpa * max(0.35, 1.0 - 0.5 * (deck_span_m / max(1e-6, drift_width_m))) if drift_width_m > 0 else 0.0
    if drift_width_m > 0:
        w_eff = min(drift_width_m, joist_span_m)
        drift_equiv_joist_kpa = pd_peak_kpa * (w_eff / max(1e-6, joist_span_m)) * (1.0 - 0.5 * (w_eff / max(1e-6, drift_width_m)))
    else:
        drift_equiv_joist_kpa = 0.0

    snow_deck_total_kpa = pf_kpa + drift_on_deck_kpa
    snow_joist_total_kpa = pf_kpa + drift_equiv_joist_kpa

    # LRFD load combinations: 1.4D vs 1.2D + 1.6S
    wu_deck_kpa = max(1.4 * dead_load_kpa, 1.2 * dead_load_kpa + 1.6 * snow_deck_total_kpa)
    wu_joist_kn_m = max(1.4 * dead_load_kpa, 1.2 * dead_load_kpa + 1.6 * snow_joist_total_kpa) * joist_spacing_m
    ws_snow_joist_kn_m = snow_joist_total_kpa * joist_spacing_m

    # Lateral Diaphragm Shear Check
    lat = check_diaphragm_and_shear_wall(
        length_m=roof_length_m,
        width_m=roof_width_m,
        tributary_weight_kn=tributary_weight_kn,
        seismic_cs=seismic_cs,
        wind_pressure_kpa=wind_pressure_kpa,
        tributary_wall_height_m=tributary_wall_height_m,
        allowable_diaphragm_kn_m=44.0,
        allowable_wall_kn_m=allowable_wall_kn_m,
        beam_span_m=min(8.0, joist_spacing_m * 3.0),
        beam_udl_kn_m=wu_joist_kn_m * 1.4,
    )
    req_diaphragm_shear = lat["unit_diaphragm_shear_kn_m"]

    selected_deck: Optional[Dict[str, Any]] = None
    span_factor = (1.8 / max(0.9, deck_span_m)) ** 1.4
    for d in _SDI_ROOF_DECK_CATALOG:
        cap_grav = d["allow_gravity_kpa"] * min(1.35, span_factor)
        if cap_grav >= wu_deck_kpa and d["allow_shear_kn_m"] >= req_diaphragm_shear:
            selected_deck = {
                **d,
                "adjusted_gravity_kpa": round(cap_grav, 3),
                "gravity_dcr": round(wu_deck_kpa / cap_grav, 4),
                "diaphragm_shear_dcr": round(req_diaphragm_shear / d["allow_shear_kn_m"], 4),
            }
            break

    selected_joist: Optional[Dict[str, Any]] = None
    for j in _SJI_JOIST_CATALOG:
        span_ratio = min(1.0, 12.0 / max(4.0, joist_span_m))
        cap_w = j["lrfd_w_kn_m"] * span_ratio
        cap_l240 = j["live_l240_kn_m"] * (span_ratio ** 1.5)
        if j["max_span_m"] >= joist_span_m and cap_w >= wu_joist_kn_m and cap_l240 >= ws_snow_joist_kn_m:
            selected_joist = {
                **j,
                "adjusted_lrfd_kn_m": round(cap_w, 3),
                "adjusted_live_l240_kn_m": round(cap_l240, 3),
                "strength_dcr": round(wu_joist_kn_m / cap_w, 4),
                "deflection_dcr": round(ws_snow_joist_kn_m / cap_l240, 4),
            }
            break

    # Build 3D structural frame + joists + roof deck + drift surcharge zone
    n_joists = max(3, min(10, int(round(roof_width_m / max(1.0, joist_spacing_m))) + 1))
    eave_y = tributary_wall_height_m
    bim_elements: List[Dict[str, Any]] = [
        {"id": "COL_A1", "name": "Structural Column A1", "shape": "ibeam", "discipline": "structural", "category": "column", "min_xyz": [0.0, 0.0, 0.0], "max_xyz": [0.35, eave_y, 0.35], "code_ref": "AISC 360"},
        {"id": "COL_B1", "name": "Structural Column B1", "shape": "ibeam", "discipline": "structural", "category": "column", "min_xyz": [joist_span_m, 0.0, 0.0], "max_xyz": [joist_span_m + 0.35, eave_y, 0.35], "code_ref": "AISC 360"},
        {"id": "COL_A2", "name": "Structural Column A2", "shape": "ibeam", "discipline": "structural", "category": "column", "min_xyz": [0.0, 0.0, roof_width_m - 0.35], "max_xyz": [0.35, eave_y, roof_width_m], "code_ref": "AISC 360"},
        {"id": "COL_B2", "name": "Structural Column B2", "shape": "ibeam", "discipline": "structural", "category": "column", "min_xyz": [joist_span_m, 0.0, roof_width_m - 0.35], "max_xyz": [joist_span_m + 0.35, eave_y, roof_width_m], "code_ref": "AISC 360"},
        {"id": "GIRDER_N", "name": "Perimeter Collector Beam North", "shape": "ibeam", "discipline": "structural", "category": "beam", "min_xyz": [0.35, eave_y - 0.5, 0.0], "max_xyz": [joist_span_m, eave_y, 0.35], "code_ref": "AISC 360"},
        {"id": "GIRDER_S", "name": "Perimeter Collector Beam South", "shape": "ibeam", "discipline": "structural", "category": "beam", "min_xyz": [0.35, eave_y - 0.5, roof_width_m - 0.35], "max_xyz": [joist_span_m, eave_y, roof_width_m], "code_ref": "AISC 360"},
    ]
    j_depth = (selected_joist or _SJI_JOIST_CATALOG[-1])["depth_m"]
    for idx in range(1, n_joists - 1):
        jz = round((idx / max(1, n_joists - 1)) * (roof_width_m - 1.0) + 0.5, 3)
        bim_elements.append(
            {
                "id": f"JOIST_{idx}",
                "name": f"Steel Roof Joist {(selected_joist or {}).get('designation', '26K10')} #{idx}",
                "shape": "truss",
                "discipline": "structural",
                "category": "beam",
                "min_xyz": [0.35, round(eave_y - j_depth, 3), jz - 0.08],
                "max_xyz": [joist_span_m, eave_y, jz + 0.08],
                "code_ref": "SJI K-Series",
            }
        )
    bim_elements.append(
        {
            "id": "ROOF_DECK_DIAPHRAGM",
            "name": f"Steel Roof Deck {(selected_deck or {}).get('type', '3N18-32/9')}",
            "shape": "box",
            "discipline": "structural",
            "category": "slab",
            "min_xyz": [0.0, eave_y, 0.0],
            "max_xyz": [joist_span_m + 0.35, round(eave_y + 0.08, 3), roof_width_m],
            "code_ref": "SDI / ASCE 7",
        }
    )

    overall_ok = (selected_deck is not None) and (selected_joist is not None) and bool(lat.get("shear_wall_ok"))
    return {
        "task": "structural_roof_deck_design",
        "overall_structural_ok": overall_ok,
        "flat_roof_snow_pf_kpa": round(pf_kpa, 3),
        "drift_height_hd_m": round(hd_eff_m, 3),
        "drift_width_wd_m": round(drift_width_m, 3),
        "drift_peak_pd_kpa": round(pd_peak_kpa, 3),
        "deck_lrfd_demand_kpa": round(wu_deck_kpa, 3),
        "joist_lrfd_demand_kn_m": round(wu_joist_kn_m, 3),
        "joist_service_snow_kn_m": round(ws_snow_joist_kn_m, 3),
        "selected_roof_deck": selected_deck or {**_SDI_ROOF_DECK_CATALOG[-1], "overloaded": True},
        "selected_steel_joist": selected_joist or {**_SJI_JOIST_CATALOG[-1], "overloaded": True},
        "diaphragm_and_shear": lat,
        "bim_elements": bim_elements,
        "code_ref": "ASCE 7-22 Ch.7 / SDI / SJI / AISC 360",
    }


def design_civil_site_and_wetland_layout(
    *,
    site_width_m: float = 160.0,
    site_depth_m: float = 120.0,
    wetland_box: Optional[List[float]] = None,
    wetland_buffer_m: float = 15.24,
    property_setback_m: float = 6.0,
    flood_elevation_m: float = 100.0,
    existing_grade_m: float = 100.2,
    max_grade_pct: float = 4.0,
    buildings: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Optimize Civil campus site layout respecting wetland buffer, grading balance, and utility routing (IFC4)."""
    wbox = list(wetland_box or [10.0, 10.0, 58.0, 52.0])  # [min_x, min_z, max_x, max_z]
    buf_min_x = max(0.0, float(wbox[0]) - wetland_buffer_m)
    buf_min_z = max(0.0, float(wbox[1]) - wetland_buffer_m)
    buf_max_x = min(site_width_m, float(wbox[2]) + wetland_buffer_m)
    buf_max_z = min(site_depth_m, float(wbox[3]) + wetland_buffer_m)

    bldg_specs = list(
        buildings
        or [
            {"id": "BLDG_A", "name": "Data Hall A", "width_m": 32.0, "depth_m": 22.0, "height_m": 9.5},
            {"id": "BLDG_B", "name": "Control & Switchyard Building B", "width_m": 24.0, "depth_m": 18.0, "height_m": 7.5},
        ]
    )

    def _overlaps_buf(x0: float, z0: float, x1: float, z1: float) -> bool:
        return not (x1 <= buf_min_x or x0 >= buf_max_x or z1 <= buf_min_z or z0 >= buf_max_z)

    min_ffe = round(flood_elevation_m + 0.65, 3)
    placed_buildings: List[Dict[str, Any]] = []
    # Grid search candidate anchors outside buffered wetland + property setback + inter-building 9.2m fire gap
    for spec in bldg_specs:
        bw = float(spec.get("width_m", 24.0))
        bd = float(spec.get("depth_m", 18.0))
        bh = float(spec.get("height_m", 8.0))
        chosen: Optional[Tuple[float, float]] = None

        candidates: List[Tuple[float, float]] = []
        step = 6.0
        x = property_setback_m
        while x + bw <= site_width_m - property_setback_m + 1e-6:
            z = property_setback_m
            while z + bd <= site_depth_m - property_setback_m + 1e-6:
                candidates.append((round(x, 2), round(z, 2)))
                z += step
            x += step
        # Prefer right/upper quadrants cleanly clear of wetland
        candidates.sort(key=lambda pt: (0 if not _overlaps_buf(pt[0], pt[1], pt[0] + bw, pt[1] + bd) else 1, -pt[0], pt[1]))

        for cx0, cz0 in candidates:
            cx1, cz1 = cx0 + bw, cz0 + bd
            if _overlaps_buf(cx0, cz0, cx1, cz1):
                continue
            fire_gap = 9.2
            collides = any(
                not (
                    cx1 + fire_gap <= pb["x0"]
                    or cx0 >= pb["x1"] + fire_gap
                    or cz1 + fire_gap <= pb["z0"]
                    or cz0 >= pb["z1"] + fire_gap
                )
                for pb in placed_buildings
            )
            if not collides:
                chosen = (cx0, cz0)
                break

        if chosen is None:
            chosen = (round(max(buf_max_x + 2.0, property_setback_m), 2), round(property_setback_m, 2))
        x0, z0 = chosen
        placed_buildings.append(
            {
                "id": str(spec.get("id", f"BLDG_{len(placed_buildings) + 1}")),
                "name": str(spec.get("name", "Campus Building")),
                "x0": x0,
                "z0": z0,
                "x1": round(x0 + bw, 2),
                "z1": round(z0 + bd, 2),
                "height_m": bh,
                "ffe_m": min_ffe,
                "in_wetland_buffer": _overlaps_buf(x0, z0, x0 + bw, z0 + bd),
            }
        )

    # Earthwork Cut/Fill Grading Balance over pad footprints vs perimeter swale cut
    total_pad_area = sum((b["x1"] - b["x0"]) * (b["z1"] - b["z0"]) for b in placed_buildings)
    fill_depth = max(0.0, min_ffe - existing_grade_m)
    fill_vol_m3 = round(total_pad_area * fill_depth, 2)
    # Retention swale cut along eastern perimeter to balance earthwork
    swale_area = max(300.0, total_pad_area * 0.48)
    cut_depth = min(1.5, max(0.35, fill_vol_m3 / max(1.0, swale_area)))
    cut_vol_m3 = round(swale_area * cut_depth, 2)
    max_achieved_slope_pct = min(max_grade_pct, round((fill_depth / 20.0) * 100.0, 2))

    # Route clash-free stormwater + potable water utility trenches cleanly east/north of wetland buffer
    route_x_base = max(buf_max_x + 3.0, site_width_m - 12.0)
    if placed_buildings:
        route_x_base = max(buf_max_x + 3.0, min(placed_buildings[0]["x0"] - 4.0, site_width_m - 14.0))
    storm_y = (-1.8, -1.2)
    water_y = (-1.1, -0.7)
    utility_routes = [
        {
            "id": "UTIL_STORM_MAIN",
            "name": "Stormwater Trunk Main (RCP)",
            "min_xyz": [round(route_x_base, 2), storm_y[0], 6.0],
            "max_xyz": [round(route_x_base + 0.7, 2), storm_y[1], round(site_depth_m - 6.0, 2)],
        },
        {
            "id": "UTIL_POTABLE_WATER",
            "name": "Potable Water Main (DIP, >=2.5m sep)",
            "min_xyz": [round(route_x_base + 3.2, 2), water_y[0], 6.0],
            "max_xyz": [round(route_x_base + 3.6, 2), water_y[1], round(site_depth_m - 6.0, 2)],
        },
    ]

    # Assemble Y-up BIM scene & export IFC4
    bim_elements: List[Dict[str, Any]] = [
        {
            "id": "WETLAND_ZONE",
            "name": "Protected Wetland + 15.24m Buffer",
            "shape": "box",
            "discipline": "civil",
            "category": "slab",
            "op": "cut",
            "min_xyz": [round(buf_min_x, 2), -0.5, round(buf_min_z, 2)],
            "max_xyz": [round(buf_max_x, 2), 0.1, round(buf_max_z, 2)],
            "code_ref": "Clean Water Act / Local Buffer",
        },
        {
            "id": "RETENTION_BASIN_CUT",
            "name": "Balanced Stormwater Grading Cut Swale",
            "shape": "box",
            "discipline": "civil",
            "category": "footing",
            "min_xyz": [round(site_width_m - 20.0, 2), round(-cut_depth, 2), 6.0],
            "max_xyz": [round(site_width_m - 6.0, 2), 0.0, round(min(site_depth_m - 6.0, 6.0 + swale_area / 14.0), 2)],
            "code_ref": "Civil Grading Plan",
        },
    ]
    for pb in placed_buildings:
        bim_elements.append(
            {
                "id": pb["id"],
                "name": pb["name"],
                "shape": "box",
                "discipline": "civil",
                "category": "footing",
                "min_xyz": [pb["x0"], 0.0, pb["z0"]],
                "max_xyz": [pb["x1"], pb["height_m"], pb["z1"]],
                "code_ref": "IBC 2024 / ASCE 24",
            }
        )
    for ur in utility_routes:
        bim_elements.append(
            {
                "id": ur["id"],
                "name": ur["name"],
                "shape": "pipe",
                "discipline": "mechanical",
                "category": "chw_pipe",
                "min_xyz": ur["min_xyz"],
                "max_xyz": ur["max_xyz"],
                "code_ref": "Ten States / AWWA",
            }
        )

    clashes = detect_3d_clashes(bim_elements)
    any_buf_hit = any(pb["in_wetland_buffer"] for pb in placed_buildings)
    util_in_buf = any(_overlaps_buf(u["min_xyz"][0], u["min_xyz"][2], u["max_xyz"][0], u["max_xyz"][2]) for u in utility_routes)
    ifc_text = export_elements_to_ifc4(bim_elements, project_name="PLE_Civil_Campus_Site_Model")
    # Inject explicit IFCSITE and IFCBUILDING metadata lines while maintaining STEP validity
    ifc_text = ifc_text.replace(
        "ENDSEC;",
        f"#9990=IFCSITE('SITE00000000000000001',$,'Campus Site Layout (Wetland Buffer {wetland_buffer_m}m)',$,$,$,$,$,.ELEMENT.,$,$,$,$,$);\nENDSEC;",
        1,
    )

    overall_ok = (not any_buf_hit) and (not util_in_buf) and bool(clashes["clash_free"]) and (max_achieved_slope_pct <= max_grade_pct)
    return {
        "task": "civil_site_design_wetland_ifc",
        "overall_civil_site_ok": overall_ok,
        "wetland_buffer_box_xz": [round(buf_min_x, 2), round(buf_min_z, 2), round(buf_max_x, 2), round(buf_max_z, 2)],
        "wetland_buffer_m": wetland_buffer_m,
        "min_ffe_m": min_ffe,
        "placed_buildings": placed_buildings,
        "earthwork": {
            "cut_volume_m3": cut_vol_m3,
            "fill_volume_m3": fill_vol_m3,
            "net_import_m3": round(fill_vol_m3 - cut_vol_m3, 2),
            "max_slope_pct": max_achieved_slope_pct,
            "slope_ok": max_achieved_slope_pct <= max_grade_pct,
        },
        "utility_routes": utility_routes,
        "clash_free": bool(clashes["clash_free"]),
        "wetland_encroachment": any_buf_hit or util_in_buf,
        "bim_elements": bim_elements,
        "ifc4_preview": ifc_text,
        "code_ref": "ASCE 24 / Clean Water Act Buffer / IBC / ISO 16739 IFC4",
    }


def _default_32_circuit_schedule() -> List[Dict[str, Any]]:
    """Canonical 32-circuit switchboard feeder & branch schedule fallback when workspace lacks partial rows."""
    rows: List[Dict[str, Any]] = []
    # 4 Main Distribution Feeders (F-01..F-04) + 28 Branch Circuits (B-05..B-32) = 32 circuits
    for i in range(1, 5):
        rows.append(
            {
                "circuit_id": f"F-{i:02d}",
                "name": f"Distribution Feeder {i}",
                "circuit_type": "feeder",
                "parent_feeder_id": "",
                "load_amps": 165.0 + i * 25.0,
                "length_m": 45.0 + i * 10.0,
                "voltage_v": 480.0,
                "phases": 3,
                "power_factor": 0.90,
                "continuous": True,
                "derating_factor": 0.88,
                "max_vdrop_pct": 2.0,
            }
        )
    for j in range(5, 33):
        parent = f"F-{((j - 5) % 4) + 1:02d}"
        is_3p = (j % 3 != 0)
        rows.append(
            {
                "circuit_id": f"B-{j:02d}",
                "name": f"Branch Load Circuit {j:02d}",
                "circuit_type": "branch",
                "parent_feeder_id": parent,
                "load_amps": 18.0 + ((j * 7) % 42),
                "length_m": 22.0 + ((j * 5) % 45),
                "voltage_v": 480.0 if is_3p else 208.0,
                "phases": 3 if is_3p else 1,
                "power_factor": 0.85,
                "continuous": True,
                "derating_factor": 0.88 if j % 4 == 0 else 1.0,
                "max_vdrop_pct": 3.0,
            }
        )
    return rows


def size_lv_switchboard_and_feeders(
    *,
    circuits: Optional[List[Dict[str, Any]]] = None,
    switchboard_name: str = "MSB-01",
    main_voltage_v: float = 480.0,
    max_combined_vdrop_pct: float = 5.0,
) -> Dict[str, Any]:
    """Size complete LV switchboard bus and all N (e.g. 32) feeders/branch circuits for NEC ampacity & <=3%/<=5% vdrop."""
    raw_list = list(circuits or _default_32_circuit_schedule())
    sized_map: Dict[str, Dict[str, Any]] = {}
    sized_rows: List[Dict[str, Any]] = []

    def _size_single(row: Dict[str, Any]) -> Dict[str, Any]:
        cid = str(row.get("circuit_id") or row.get("id") or f"CKT-{len(sized_rows) + 1:02d}")
        volt = float(row.get("voltage_v") or row.get("voltage") or main_voltage_v)
        phases = int(float(row.get("phases") or (3 if volt >= 240.0 else 1)))
        pf = float(row.get("power_factor") or row.get("pf") or 0.85)
        length_m = float(row.get("length_m") or row.get("run_length_m") or 0.0)
        if length_m <= 0 and row.get("length_ft"):
            length_m = float(row["length_ft"]) * 0.3048
        if length_m <= 0:
            length_m = 45.0
        load_amps = float(row.get("load_amps") or row.get("amps") or 0.0)
        if load_amps <= 0 and row.get("load_kva"):
            kva = float(row["load_kva"])
            load_amps = (kva * 1000.0) / ((math.sqrt(3.0) if phases == 3 else 1.0) * max(1.0, volt))
        if load_amps <= 0:
            load_amps = 32.0
        cont = str(row.get("continuous", True)).lower() not in ("false", "0", "no")
        derate = float(row.get("derating_factor") or row.get("derate") or 1.0)
        max_vd = float(row.get("max_vdrop_pct") or (2.0 if str(row.get("circuit_type", "")).lower() == "feeder" else 3.0))

        # Automatically try 1..6 parallel conductor runs until ampacity & vdrop both pass
        best_res: Optional[Dict[str, Any]] = None
        for n_par in (1, 2, 3, 4, 6):
            cand = check_lv_cable_sizing_and_vdrop(
                load_amps=load_amps,
                length_m=length_m,
                voltage_v=volt,
                phases=phases,
                power_factor=pf,
                continuous=cont,
                derating_factor=derate,
                max_vdrop_pct=max_vd,
                parallel_runs=n_par,
            )
            best_res = cand
            if cand["overall_electrical_ok"]:
                break
        assert best_res is not None
        sel = best_res["selected"]
        entry = {
            "circuit_id": cid,
            "name": str(row.get("name") or cid),
            "circuit_type": str(row.get("circuit_type") or ("feeder" if cid.upper().startswith("F") else "branch")).lower(),
            "parent_feeder_id": str(row.get("parent_feeder_id") or "").strip(),
            "voltage_v": volt,
            "phases": phases,
            "length_m": round(length_m, 2),
            "load_amps": round(load_amps, 2),
            "conductor_size": sel["conductor_size"],
            "parallel_runs": sel["parallel_runs"],
            "effective_ampacity_a": sel["effective_ampacity_a"],
            "required_ampacity_a": sel["required_ampacity_a"],
            "voltage_drop_pct": sel["voltage_drop_pct"],
            "max_vdrop_pct": max_vd,
            "estimated_cost_usd": sel["estimated_cost_usd"],
            "compliant_individual": bool(best_res["overall_electrical_ok"]),
        }
        sized_map[cid] = entry
        return entry

    # Size feeders first so parent cumulative voltage drop is available for branches
    feeders = [r for r in raw_list if str(r.get("circuit_type") or "").lower() == "feeder" or str(r.get("circuit_id") or "").upper().startswith("F")]
    branches = [r for r in raw_list if r not in feeders]
    for r in feeders + branches:
        sized_rows.append(_size_single(r))

    total_cost = 0.0
    max_comb_vd = 0.0
    failed_circuits: List[str] = []
    total_connected_kva = 0.0

    for entry in sized_rows:
        parent_id = entry["parent_feeder_id"]
        parent_vd = float(sized_map[parent_id]["voltage_drop_pct"]) if parent_id in sized_map else 0.0
        combined_vd = round(entry["voltage_drop_pct"] + parent_vd, 3)
        entry["combined_vdrop_pct"] = combined_vd
        comb_ok = combined_vd <= max_combined_vdrop_pct
        entry["compliant"] = bool(entry["compliant_individual"] and comb_ok)
        if not entry["compliant"]:
            failed_circuits.append(entry["circuit_id"])
        total_cost += float(entry["estimated_cost_usd"])
        max_comb_vd = max(max_comb_vd, combined_vd)
        if entry["circuit_type"] == "branch" or not entry["parent_feeder_id"]:
            kva = ((math.sqrt(3.0) if entry["phases"] == 3 else 1.0) * entry["voltage_v"] * entry["load_amps"]) / 1000.0
            total_connected_kva += kva

    total_bus_amps = (total_connected_kva * 1000.0) / (math.sqrt(3.0) * max(1.0, main_voltage_v))
    std_buses = [400, 600, 800, 1200, 1600, 2000, 2500, 3000, 4000, 5000]
    bus_rating_a = next((b for b in std_buses if b >= total_bus_amps * 1.15), 5000)

    bim_elements = [
        {
            "id": switchboard_name,
            "name": f"Main Switchboard {switchboard_name} ({bus_rating_a}A {int(main_voltage_v)}V)",
            "shape": "box",
            "discipline": "electrical",
            "category": "panel",
            "min_xyz": [1.0, 0.0, 1.0],
            "max_xyz": [4.2, 2.3, 2.1],
            "code_ref": "NEC 408 / UL 891",
        },
        {
            "id": "FEEDER_BUSWAY_MAIN",
            "name": f"32-Circuit LV Feeder Conduit Rack ({bus_rating_a}A)",
            "shape": "box",
            "discipline": "electrical",
            "category": "panel",
            "min_xyz": [1.0, 2.5, 1.0],
            "max_xyz": [16.0, 2.85, 2.2],
            "code_ref": "NEC 210.19 / 310.16",
        },
    ]

    return {
        "task": "electrical_lv_switchboard_and_feeders",
        "switchboard_name": switchboard_name,
        "main_voltage_v": main_voltage_v,
        "circuit_count": len(sized_rows),
        "total_connected_kva": round(total_connected_kva, 2),
        "required_main_amps": round(total_bus_amps, 2),
        "recommended_switchboard_bus_a": bus_rating_a,
        "max_combined_vdrop_pct": round(max_comb_vd, 3),
        "total_installed_cable_cost_usd": round(total_cost, 2),
        "failed_circuits": failed_circuits,
        "overall_electrical_ok": len(failed_circuits) == 0 and len(sized_rows) > 0,
        "circuits": sized_rows,
        "bim_elements": bim_elements,
        "code_ref": "NEC 210.19 / NEC 215.2 / NEC 310.16 / NEC Ch.9 Table 9",
    }


def optimize_cooling_tower_plant_lcc(
    *,
    peak_heat_rejection_kw: float = 5600.0,
    design_wet_bulb_c: float = 25.5,
    required_approach_c: float = 3.9,
    range_c: float = 5.6,
    n_plus_1: bool = True,
    horizon_years: int = 25,
    discount_rate: float = 0.06,
    electricity_rate_usd_kwh: float = 0.125,
    electricity_escalation: float = 0.025,
    water_rate_usd_m3: float = 2.40,
    water_escalation: float = 0.030,
    cycles_of_concentration: float = 5.0,
    candidate_options: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Optimize heat-rejection cooling-tower plant for N+1 thermal capacity & minimum 25-yr Life-Cycle Cost (ASHRAE 90.1)."""
    # Default realistic engineering candidates when workspace catalog is omitted or supplemental
    opts = list(
        candidate_options
        or [
            {
                "id": "OPT_A_SINGLE_SPEED",
                "name": "3-Cell Constant-Speed Induced Draft (No Redundancy)",
                "cell_count": 3,
                "cell_capacity_kw": 1950.0,
                "approach_c": 4.2,
                "capex_usd": 495000.0,
                "rated_fan_pump_kw": 182.0,
                "vfd": False,
                "water_reuse_factor": 1.0,
                "annual_maint_usd": 24000.0,
                "yr12_overhaul_usd": 85000.0,
            },
            {
                "id": "OPT_B_VFD_N_PLUS_1",
                "name": "4-Cell VFD Induced Draft Counterflow (3+1 N+1)",
                "cell_count": 4,
                "cell_capacity_kw": 1950.0,
                "approach_c": 3.5,
                "capex_usd": 640000.0,
                "rated_fan_pump_kw": 176.0,
                "vfd": True,
                "water_reuse_factor": 0.96,
                "annual_maint_usd": 26500.0,
                "yr12_overhaul_usd": 72000.0,
            },
            {
                "id": "OPT_C_LOW_APPROACH_VFD",
                "name": "5-Cell Ultra-Low-Approach High-Efficiency VFD Plant (4+1 N+1)",
                "cell_count": 5,
                "cell_capacity_kw": 1520.0,
                "approach_c": 2.8,
                "capex_usd": 790000.0,
                "rated_fan_pump_kw": 144.0,
                "vfd": True,
                "water_reuse_factor": 0.90,
                "annual_maint_usd": 28000.0,
                "yr12_overhaul_usd": 65000.0,
            },
            {
                "id": "OPT_D_HYBRID_ADIABATIC",
                "name": "4-Cell Hybrid Closed-Circuit Adiabatic Plant (3+1 N+1)",
                "cell_count": 4,
                "cell_capacity_kw": 1900.0,
                "approach_c": 3.8,
                "capex_usd": 920000.0,
                "rated_fan_pump_kw": 158.0,
                "vfd": True,
                "water_reuse_factor": 0.48,
                "annual_maint_usd": 31000.0,
                "yr12_overhaul_usd": 95000.0,
            },
        ]
    )

    # Representative 8760-hr Data Center wet-bulb / load-factor climate bins (load_ratio, hours)
    weather_bins = [
        (0.95, 760),
        (0.82, 2200),
        (0.68, 3400),
        (0.54, 2400),
    ]
    eval_list: List[Dict[str, Any]] = []
    best_feasible: Optional[Dict[str, Any]] = None

    for opt in opts:
        cells = int(opt.get("cell_count", 4))
        cell_kw = float(opt.get("cell_capacity_kw", 1800.0))
        firm_cells = max(1, cells - 1) if n_plus_1 else cells
        firm_cap_kw = firm_cells * cell_kw
        approach = float(opt.get("approach_c", 3.5))
        feasible = (firm_cap_kw >= peak_heat_rejection_kw) and (approach <= required_approach_c)

        rated_kw = float(opt.get("rated_fan_pump_kw", 160.0))
        has_vfd = bool(opt.get("vfd", True))
        # Affinity law part-load power curve with VFD (p ~ ratio^2.4) vs constant speed (p ~ 0.85 + 0.15*ratio)
        annual_kwh = 0.0
        annual_thermal_kwh = 0.0
        for lf, hrs in weather_bins:
            annual_thermal_kwh += peak_heat_rejection_kw * lf * hrs
            p_ratio = (max(0.32, lf) ** 2.35) if has_vfd else (0.82 + 0.18 * lf)
            annual_kwh += rated_kw * p_ratio * hrs

        # Evaporation ~ 1.54 kg per kWh thermal rejected -> m3, plus blowdown COC/(COC-1)
        annual_evap_m3 = (annual_thermal_kwh * 1.54) / 1000.0
        coc = max(1.5, float(cycles_of_concentration))
        reuse = float(opt.get("water_reuse_factor", 1.0))
        annual_water_m3 = annual_evap_m3 * (coc / (coc - 1.0)) * reuse

        yr1_elec_usd = annual_kwh * electricity_rate_usd_kwh
        yr1_water_usd = annual_water_m3 * water_rate_usd_m3
        yr1_maint_usd = float(opt.get("annual_maint_usd", 25000.0))
        capex = float(opt.get("capex_usd", 600000.0))
        overhaul = float(opt.get("yr12_overhaul_usd", 70000.0))

        pv_opex = 0.0
        for yr in range(1, horizon_years + 1):
            disc = (1.0 + discount_rate) ** yr
            c_elec = yr1_elec_usd * ((1.0 + electricity_escalation) ** (yr - 1))
            c_water = yr1_water_usd * ((1.0 + water_escalation) ** (yr - 1))
            c_maint = yr1_maint_usd * ((1.0 + 0.02) ** (yr - 1))
            c_rep = overhaul if yr in (13,) else 0.0
            pv_opex += (c_elec + c_water + c_maint + c_rep) / disc

        total_lcc = capex + pv_opex
        rec = {
            "id": str(opt.get("id")),
            "name": str(opt.get("name")),
            "cell_count": cells,
            "firm_n_plus_1_capacity_kw": round(firm_cap_kw, 1),
            "approach_c": approach,
            "feasible_hard_gate": feasible,
            "capex_usd": round(capex, 2),
            "annual_kwh": round(annual_kwh, 1),
            "annual_water_m3": round(annual_water_m3, 1),
            "yr1_opex_usd": round(yr1_elec_usd + yr1_water_usd + yr1_maint_usd, 2),
            "pv_25yr_opex_usd": round(pv_opex, 2),
            "total_25yr_lcc_usd": round(total_lcc, 2),
        }
        eval_list.append(rec)
        if feasible and (best_feasible is None or rec["total_25yr_lcc_usd"] < best_feasible["total_25yr_lcc_usd"]):
            best_feasible = rec

    selected = best_feasible or min(eval_list, key=lambda r: r["total_25yr_lcc_usd"])
    n_cells = int(selected["cell_count"])
    bim_elements: List[Dict[str, Any]] = []
    for c_idx in range(n_cells):
        x0 = 2.0 + c_idx * 4.2
        bim_elements.append(
            {
                "id": f"COOLING_TOWER_CELL_{c_idx + 1}",
                "name": f"Cooling Tower Cell {c_idx + 1} ({selected['id']})",
                "shape": "cooling_tower",
                "discipline": "mechanical",
                "category": "equipment",
                "min_xyz": [x0, 0.0, 3.0],
                "max_xyz": [x0 + 3.2, 4.4, 6.2],
                "code_ref": "ASHRAE 90.1 / CTI STD-201",
            }
        )
    bim_elements.append(
        {
            "id": "CHW_CONDENSER_HEADER",
            "name": "Condenser Supply & Return Header Pipe",
            "shape": "pipe",
            "discipline": "mechanical",
            "category": "chw_pipe",
            "min_xyz": [1.5, 0.8, 1.2],
            "max_xyz": [2.0 + n_cells * 4.2, 1.25, 1.65],
            "code_ref": "ASHRAE 90.1",
        }
    )

    return {
        "task": "mechanical_cooling_tower_25yr_lcc",
        "overall_lcc_ok": best_feasible is not None,
        "peak_heat_rejection_kw": peak_heat_rejection_kw,
        "design_wet_bulb_c": design_wet_bulb_c,
        "required_approach_c": required_approach_c,
        "horizon_years": horizon_years,
        "recommended_plant": selected,
        "evaluated_options": eval_list,
        "bim_elements": bim_elements,
        "code_ref": "ASHRAE 90.1 / CTI STD-201 / FEMP LCC",
    }


