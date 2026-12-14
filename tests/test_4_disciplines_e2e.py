from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import pytest
import websockets

from ple_harness.agent import LocalWorkspaceBridge, PLEEngineeringAgent, PLEHarnessRuntime
from ple_harness.config import HarnessConfig
from ple_harness.engineering.cad_understanding import deep_parse_ifc_step
from ple_harness.models import PLEAutonomousHarnessModel, resolve_model_provider
from ple_harness.security.sandbox import SecurityGuard
from serve import handle_ws_connection


async def _run_ws_task(runtime: PLEHarnessRuntime, workdir: Path, session: str, instruction: str) -> Dict[str, Any]:
    """Execute one full engineering task through WebSocket Protocol v1 (`serve.py`)."""
    files_written: Dict[str, bytes] = {}
    done_frame: Dict[str, Any] = {}
    usage_frame: Dict[str, Any] = {}

    async with websockets.serve(lambda ws: handle_ws_connection(ws, runtime), "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        async with websockets.connect(f"ws://127.0.0.1:{port}") as ws:
            await ws.send(
                json.dumps(
                    {
                        "type": "task",
                        "protocol": 1,
                        "session": session,
                        "instruction": instruction,
                        "workdir": str(workdir),
                        "limits": {"agent_timeout_sec": 120},
                        "mcp_servers": [],
                    }
                )
            )
            async for raw in ws:
                msg = json.loads(raw)
                t = msg.get("type")
                if t == "exec":
                    proc = subprocess.run(
                        msg["command"], shell=True, cwd=str(workdir), text=True, capture_output=True
                    )
                    await ws.send(
                        json.dumps(
                            {
                                "type": "result",
                                "id": msg["id"],
                                "ok": True,
                                "exit_code": proc.returncode,
                                "output": (proc.stdout or "") + (proc.stderr or ""),
                            }
                        )
                    )
                elif t == "read_file":
                    target = (workdir / msg["path"]).resolve()
                    if target.exists() and target.is_file():
                        b = target.read_bytes()
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "result",
                                    "id": msg["id"],
                                    "ok": True,
                                    "content_b64": base64.b64encode(b).decode("ascii"),
                                    "size": len(b),
                                }
                            )
                        )
                    else:
                        await ws.send(json.dumps({"type": "result", "id": msg["id"], "ok": False, "error": "Not found"}))
                elif t == "write_file":
                    target = (workdir / msg["path"]).resolve()
                    target.parent.mkdir(parents=True, exist_ok=True)
                    raw_b = base64.b64decode(msg["content_b64"])
                    mode = "ab" if msg.get("append") else "wb"
                    with target.open(mode) as fh:
                        fh.write(raw_b)
                    files_written[msg["path"]] = target.read_bytes()
                    await ws.send(json.dumps({"type": "result", "id": msg["id"], "ok": True, "size": len(raw_b)}))
                elif t == "usage":
                    usage_frame = msg
                elif t == "done":
                    done_frame = msg
                    break
                elif t == "error":
                    pytest.fail(f"Unexpected error frame: {msg}")

    return {"done": done_frame, "usage": usage_frame, "written": files_written}


@pytest.mark.asyncio
async def test_autonomous_harness_solves_all_4_engineering_disciplines(tmp_path: Path) -> None:
    assert isinstance(resolve_model_provider("ple-harness/cad-solver-v1"), PLEAutonomousHarnessModel)

    # ------------------------------------------------------------------
    # (A) STRUCTURAL: Seismic/Wind Diaphragm Shear & W18x40 Beam Check
    # ------------------------------------------------------------------
    ws_struct = tmp_path / "structural_proj"
    ws_struct.mkdir()
    (ws_struct / "RevA_Old.md").write_text(
        "SUPERSEDED: Roof diaphragm tributary_weight_kn = 2500 kN. Seismic_cs = 0.10.\n",
        encoding="utf-8",
    )
    (ws_struct / "Addendum_RevB.md").write_text(
        "Rev B supersedes Rev A: length_m = 30.0 m, width_m = 20.0 m, tributary_weight_kn = 3200.0 kN, "
        "seismic_cs = 0.16, allowable_diaphragm_kn_m = 28.0, allowable_wall_kn_m = 35.0, Code ASCE 7 / AISC 360.\n",
        encoding="utf-8",
    )
    (ws_struct / "loads.json").write_text(
        json.dumps({"beam_span_m": 6.0, "beam_udl_kn_m": 28.0, "beam_zx_cm3": 1850.0}),
        encoding="utf-8",
    )

    rt_struct = PLEHarnessRuntime(HarnessConfig(state_dir=tmp_path / "st_s", model_api="ple-harness/cad-solver-v1"))
    out_s = await _run_ws_task(
        rt_struct,
        ws_struct,
        "e2e-struct",
        "Check roof deck diaphragm shear, shear-wall DCR, and W18x40 beam flexure using latest Addendum Rev B; "
        "write deliverables/structural_shear_calc.json and deliverables/structural_report.md.",
    )
    assert out_s["done"]["final_message"]
    calc_s = json.loads((ws_struct / "deliverables/structural_shear_calc.json").read_text(encoding="utf-8"))
    dcr_res = calc_s["calculations"]["diaphragm_shear_check"]
    assert dcr_res["governing_load_case"] == "SEISMIC"
    assert abs(dcr_res["seismic_base_shear_kn"] - 512.0) < 0.5  # 3200 * 0.16 (Rev B), NOT 2500 * 0.10 (Rev A)
    assert dcr_res["overall_structural_ok"] is True
    assert (ws_struct / "deliverables/structural_report.md").exists()

    # ------------------------------------------------------------------
    # (B) CIVIL: Spread Footing Optimization + Clay Settlement + Spillway
    # ------------------------------------------------------------------
    ws_civil = tmp_path / "civil_proj"
    ws_civil.mkdir()
    (ws_civil / "geotech.json").write_text(
        json.dumps(
            {
                "column_load_kn": 1600.0,
                "allowable_bearing_kpa": 200.0,
                "max_settlement_mm": 25.0,
                "clay_thickness_m": 3.0,
                "cc": 0.22,
                "e0": 0.90,
                "sigma0_kpa": 110.0,
                "bottom_width_m": 4.0,
                "side_slope_z": 1.5,
                "flow_depth_m": 1.6,
                "channel_depth_m": 2.2,
                "bed_slope": 0.004,
                "design_flow_m3_s": 15.0,
            }
        ),
        encoding="utf-8",
    )
    rt_civil = PLEHarnessRuntime(HarnessConfig(state_dir=tmp_path / "st_c", model_api="ple-harness/cad-solver-v1"))
    await _run_ws_task(
        rt_civil,
        ws_civil,
        "e2e-civil",
        "Size clay spread footing per ACI 318-19 bearing & consolidation settlement caps and check emergency spillway hydraulics; "
        "write deliverables/foundation_calc.json and deliverables/foundation_settlement_memo.md.",
    )
    calc_c = json.loads((ws_civil / "deliverables/foundation_calc.json").read_text(encoding="utf-8"))
    assert calc_c["calculations"]["footing_optimize"]["overall_civil_ok"] is True
    assert calc_c["calculations"]["footing_optimize"]["recommended_width_m"] >= 2.8  # sqrt(1600/200)=2.83 -> >=2.9m
    assert calc_c["calculations"]["spillway_check"]["overall_hydraulics_ok"] is True
    assert (ws_civil / "deliverables/foundation_settlement_memo.md").exists()

    # ------------------------------------------------------------------
    # (C) ELECTRICAL: NEC 210.19 LV Feeder Sizing & Voltage Drop Check
    # ------------------------------------------------------------------
    ws_elec = tmp_path / "elec_proj"
    ws_elec.mkdir()
    (ws_elec / "panel_schedule.csv").write_text(
        "feeder_id,load_amps,length_m,voltage_v,power_factor\nSB-MAIN,145,75,480,0.85\n",
        encoding="utf-8",
    )
    (ws_elec / "E-301.md").write_text(
        "# Division 26 Switchboard Spec\nConduit derating_factor = 0.88. Max voltage drop = 3.0%. Code: NEC 210.19.\n",
        encoding="utf-8",
    )
    rt_elec = PLEHarnessRuntime(HarnessConfig(state_dir=tmp_path / "st_e", model_api="ple-harness/cad-solver-v1"))
    await _run_ws_task(
        rt_elec,
        ws_elec,
        "e2e-elec",
        "Size 480V 3-phase copper feeder SB-MAIN per NEC 210.19 with 125% continuous load & <=3% voltage drop; "
        "write deliverables/lv_cable_schedule.json and deliverables/electrical_report.md.",
    )
    calc_e = json.loads((ws_elec / "deliverables/lv_cable_schedule.json").read_text(encoding="utf-8"))
    el_res = calc_e["calculations"]["lv_cable_sizing_check"]
    assert el_res["overall_electrical_ok"] is True
    assert el_res["selected"]["voltage_drop_pct"] <= 3.0
    assert el_res["selected"]["effective_ampacity_a"] >= el_res["selected"]["required_ampacity_a"]

    # ------------------------------------------------------------------
    # (D) MECHANICAL + 3D CAD: IFC4/DXF Clash Resolution + Cooling Tower NPV
    # ------------------------------------------------------------------
    ws_mech = tmp_path / "mech_proj"
    ws_mech.mkdir()
    (ws_mech / "bay.ifc").write_text(
        "\n".join(
            [
                "ISO-10303-21;",
                "HEADER;FILE_SCHEMA(('IFC4'));ENDSEC;",
                "DATA;",
                "#1=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);",
                "#10=IFCCARTESIANPOINT((5000.,2000.,3400.));",
                "#11=IFCAXIS2PLACEMENT3D(#10,$,$);",
                "#12=IFCLOCALPLACEMENT($,#11);",
                "#13=IFCRECTANGLEPROFILEDEF(.AREA.,'W18x40 Beam',$,300.,450.);",
                "#14=IFCEXTRUDEDAREASOLID(#13,#11,$,6000.);",
                "#15=IFCBEAM('B1',$,'Girder W18x40',$,$,#12,#14,$);",
                "#20=IFCCARTESIANPOINT((5000.,2000.,3500.));",
                "#21=IFCAXIS2PLACEMENT3D(#20,$,$);",
                "#22=IFCLOCALPLACEMENT($,#21);",
                "#23=IFCRECTANGLEPROFILEDEF(.AREA.,'Supply Duct',$,900.,600.);",
                "#24=IFCEXTRUDEDAREASOLID(#23,#21,$,400.);",
                "#25=IFCDUCTSEGMENT('D1',$,'Supply Duct 24x14',$,$,#22,#24,$);",
                "ENDSEC;",
            ]
        ),
        encoding="utf-8",
    )
    (ws_mech / "cooling_tower.json").write_text(
        json.dumps({"capex_usd": 420000.0, "annual_energy_usd": 45000.0, "annual_water_maint_usd": 18000.0, "years": 25}),
        encoding="utf-8",
    )
    rt_mech = PLEHarnessRuntime(HarnessConfig(state_dir=tmp_path / "st_m", model_api="ple-harness/cad-solver-v1"))
    await _run_ws_task(
        rt_mech,
        ws_mech,
        "e2e-mech",
        "Inspect bay.ifc MEP/structural clash, reroute duct below beam soffit via RL optimization, "
        "compute 25-year cooling tower NPV per ASHRAE 90.1, export deliverables/routed_model.ifc, "
        "and write deliverables/mep_calc.json and deliverables/mep_report.md.",
    )
    calc_m = json.loads((ws_mech / "deliverables/mep_calc.json").read_text(encoding="utf-8"))
    assert calc_m["calculations"]["rl_policy_optimize"]["recommended_action"] == "reroute_below_soffit"
    assert calc_m["calculations"]["clash_detect_3d"]["clash_free"] is True
    assert calc_m["calculations"]["cooling_tower_npv"]["total_25yr_lifecycle_cost_usd"] > 420000.0

    # Re-parse exported IFC4 model directly from disk to confirm zero clashes!
    exported_ifc = ws_mech / "deliverables/routed_model.ifc"
    assert exported_ifc.exists()
    reparsed = deep_parse_ifc_step(exported_ifc.read_text(encoding="utf-8"), "routed_model.ifc")
    assert len(reparsed["bim_elements"]) >= 2
    assert reparsed["clash_report"]["clash_free"] is True


def test_harness_cli_local_execution(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    wd = tmp_path / "cli_civil"
    wd.mkdir()
    (wd / "site.json").write_text(
        json.dumps({"column_load_kn": 1200.0, "allowable_bearing_kpa": 240.0, "clay_thickness_m": 2.0, "cc": 0.18}),
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PLE_STATE_DIR"] = str(tmp_path / "cli_state")
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "harness.py"),
            "--workdir",
            str(wd),
            "--model",
            "ple-harness/cad-solver-v1",
            "--instruction",
            "Optimize spread footing bearing capacity and settlement per ACI 318-19; write deliverables/cli_calc.json.",
        ],
        cwd=str(repo_root),
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    out_json = json.loads(proc.stdout)
    assert out_json["verification"]["passed"] is True
    assert (wd / "deliverables/cli_calc.json").exists()
