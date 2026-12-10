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
