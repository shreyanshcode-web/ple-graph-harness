from __future__ import annotations

import pytest

from ple_harness.engineering import (
    check_cooling_tower_npv,
    check_footing_bearing_and_settlement,
    convert_unit,
    detect_3d_clashes,
    parse_dxf_ascii,
    parse_ifc_step,
)
from ple_harness.telemetry.api import DEFAULT_SAMPLE_BIM_SCENE


def test_3d_clash_detection_and_resolution() -> None:
    report = detect_3d_clashes(DEFAULT_SAMPLE_BIM_SCENE["elements"])
    assert report["clash_free"] is False
    assert report["hard_clash_count"] >= 1

    # Reroute duct below W18x40 beam soffit (+3.45m)
    fixed = [dict(e) for e in DEFAULT_SAMPLE_BIM_SCENE["elements"]]
    for e in fixed:
        if e["id"] == "DUCT-M1":
            e["min_xyz"] = [0.5, 3.00, 2.5]
            e["max_xyz"] = [11.5, 3.35, 3.15]

    clean_report = detect_3d_clashes(fixed)
    assert clean_report["clash_free"] is True
    assert clean_report["hard_clash_count"] == 0


def test_unit_conversions_and_dimension_guards() -> None:
    flow = convert_unit(145.0, "GPM", "L/s")
    assert abs(flow["converted_value"] - 9.148) < 0.02

    stress = convert_unit(4000.0, "psi", "MPa")
    assert abs(stress["converted_value"] - 27.579) < 0.05

    with pytest.raises(ValueError):
        convert_unit(10.0, "kN", "GPM")


def test_geotechnical_and_cooling_tower_solvers() -> None:
    ftg = check_footing_bearing_and_settlement(
        column_load_kn=900.0,
        width_m=2.5,
        length_m=2.5,
        allowable_bearing_kpa=180.0,
        clay_thickness_m=4.0,
        cc=0.25,
        e0=0.9,
        sigma0_kpa=95.0,
    )
    assert ftg["bearing_ok"] is True
    assert ftg["estimated_settlement_mm"] > 0

    npv = check_cooling_tower_npv(
        capex_usd=280_000.0,
        annual_energy_usd=42_000.0,
        annual_water_maint_usd=11_500.0,
        discount_rate=0.06,
        years=25,
    )
    assert npv["total_25yr_lifecycle_cost_usd"] > 900_000.0


def test_ifc4_and_dxf_parsers() -> None:
    ifc_sample = """ISO-10303-21;
HEADER;
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#10=IFCCARTESIANPOINT((1.0,2.0,3.5));
#20=IFCBEAM('2O2Fr$t4X7Zf8NOew3FLOH',#5,'W24x68_Grid2',$,$,$,$,$);
#21=IFCDUCTSEGMENT('3P3Gs$u5Y8Ag9OPfx4GMPI',#5,'Supply_Duct_24x14',$,$,$,$,$);
ENDSEC;"""
    ifc = parse_ifc_step(ifc_sample, "building.ifc")
    assert ifc["schema"] == "IFC4"
    assert len(ifc["elements"]) == 2

    dxf_sample = "0\nSECTION\n2\nENTITIES\n0\nLINE\n8\nS-BEAM\n0\nTEXT\n8\nM-ANNO\n1\nCHW 145 GPM\n0\nENDSEC\n0\nEOF\n"
    dxf = parse_dxf_ascii(dxf_sample, "plan.dxf")
    assert "S-BEAM" in dxf["layers"]
    assert "CHW 145 GPM" in dxf["callouts"]
