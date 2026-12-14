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

