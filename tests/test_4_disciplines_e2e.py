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


@pytest.mark.asyncio
async def test_showcase_4_tasks_multifile_and_huggingface_kaggle_models(tmp_path: Path) -> None:
    """E2E verification of all 4 exact PLE showcase tasks (31/6/30/50 files) using HF+Kaggle models."""
    from ple_harness.models import HuggingFaceKaggleProvider
    import csv

    # 0. Verify HuggingFace <-> Kaggle model mapping & provider instantiation
    hf_qwen = resolve_model_provider("huggingface/Qwen/Qwen2.5-Coder-3B-Instruct")
    assert isinstance(hf_qwen, HuggingFaceKaggleProvider)
    assert hf_qwen.huggingface_repo_id == "Qwen/Qwen2.5-Coder-3B-Instruct"
    assert hf_qwen.kaggle_model == "qwen-lm/qwen2.5-coder/Transformers/3b-instruct"

    kg_gemma = resolve_model_provider("kaggle/google/gemma-4/Transformers/gemma-4-e2b-it")
    assert isinstance(kg_gemma, HuggingFaceKaggleProvider)
    assert kg_gemma.huggingface_repo_id == "google/gemma-4-E2B-it"

    # ------------------------------------------------------------------
    # (A) STRUCTURAL SHOWCASE: Roof deck design (31 input files)
    # ------------------------------------------------------------------
    ws_roof = tmp_path / "task_a_roof_deck"
    ws_roof.mkdir()
    (ws_roof / "RevA_SuperSeded.md").write_text("SUPERSEDED BY Addendum_RevB: ground_snow_pg_kpa = 0.90\n", encoding="utf-8")
    (ws_roof / "Addendum_RevB.md").write_text(
        "Rev B Structural Spec: ground_snow_pg_kpa = 1.92, dead_load_kpa = 1.25, "
        "parapet_or_step_height_m = 1.20, joist_span_m = 12.0, joist_spacing_m = 1.80, "
        "roof_length_m = 36.0, roof_width_m = 24.0, tributary_weight_kn = 4400.0, seismic_cs = 0.18.\n",
        encoding="utf-8",
    )
    for i in range(1, 30):
        (ws_roof / f"calc_note_{i:02d}.txt").write_text(f"Structural calculation sheet #{i} — SDI/SJI/ASCE 7 ref.\n", encoding="utf-8")
    assert len(list(ws_roof.glob("*"))) == 31

    rt_roof = PLEHarnessRuntime(HarnessConfig(state_dir=tmp_path / "st_roof", model_api="huggingface/Qwen/Qwen2.5-Coder-3B-Instruct"))
    await _run_ws_task(
        rt_roof,
        ws_roof,
        "showcase-a",
        "Design structural steel roof deck and joists for gravity, snow drift, and lateral diaphragm shear; "
        "write deliverables/roof_calc.json, deliverables/roof_report.md, and deliverables/roof_frame.ifc.",
    )
    roof_calc = json.loads((ws_roof / "deliverables/roof_calc.json").read_text(encoding="utf-8"))
    rd = roof_calc["calculations"]["roof_deck_design"]
    assert rd["overall_structural_ok"] is True
    assert rd["flat_roof_snow_pf_kpa"] > 1.2
    assert rd["drift_height_hd_m"] > 0.0
    assert rd["selected_roof_deck"]["type"]
    assert rd["selected_steel_joist"]["designation"]
    assert (ws_roof / "deliverables/roof_frame.ifc").exists()

    # ------------------------------------------------------------------
    # (B) CIVIL SHOWCASE: Site design + wetland buffer layout (6 input files)
    # ------------------------------------------------------------------
    ws_site = tmp_path / "task_b_site_design"
    ws_site.mkdir()
    (ws_site / "site_params.json").write_text(
        json.dumps(
            {
                "site_width_m": 160.0,
                "site_depth_m": 120.0,
                "wetland_box": [10.0, 10.0, 56.0, 50.0],
                "wetland_buffer_m": 15.24,
                "flood_elevation_m": 100.0,
                "existing_grade_m": 100.2,
                "buildings": [
                    {"id": "DH_A", "name": "Data Hall A", "width_m": 32.0, "depth_m": 22.0, "height_m": 9.5},
                    {"id": "SUB_B", "name": "Campus Substation", "width_m": 22.0, "depth_m": 16.0, "height_m": 7.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    for idx, nm in enumerate(("wetland_delineation.md", "geotech_grading.txt", "utility_tiein.txt", "zoning_setbacks.md", "stormwater_rules.md"), start=1):
        (ws_site / nm).write_text(f"Civil Site Spec #{idx}: Maintain 15.24m wetland buffer & balanced cut/fill.\n", encoding="utf-8")
    assert len(list(ws_site.glob("*"))) == 6

    rt_site = PLEHarnessRuntime(HarnessConfig(state_dir=tmp_path / "st_site", model_api="kaggle/google/gemma-4/Transformers/gemma-4-e2b-it"))
    await _run_ws_task(
        rt_site,
        ws_site,
        "showcase-b",
        "Design campus civil site layout for buildings, grading cut/fill balance, and utility routes respecting "
        "wetland buffer limits and export IFC4 at deliverables/site_layout.ifc plus deliverables/site_calc.json.",
    )
    site_calc = json.loads((ws_site / "deliverables/site_calc.json").read_text(encoding="utf-8"))
    cs = site_calc["calculations"]["civil_site_layout"]
    assert cs["overall_civil_site_ok"] is True
    assert cs["wetland_encroachment"] is False
    assert cs["clash_free"] is True
    assert len(cs["placed_buildings"]) == 2
    site_ifc = ws_site / "deliverables/site_layout.ifc"
    assert site_ifc.exists()
    ifc_txt = site_ifc.read_text(encoding="utf-8")
    assert "FILE_SCHEMA(('IFC4'))" in ifc_txt
    assert deep_parse_ifc_step(ifc_txt, "site_layout.ifc")["clash_report"]["clash_free"] is True

    # ------------------------------------------------------------------
    # (C) ELECTRICAL SHOWCASE: Switchboard & 32 feeders/branches (30 input files)
    # ------------------------------------------------------------------
    ws_lv = tmp_path / "task_c_lv_sizing"
    ws_lv.mkdir()
    for grp in range(4):
        csv_lines = ["circuit_id,name,circuit_type,parent_feeder_id,load_amps,length_m,voltage_v,phases,power_factor,continuous,derating_factor"]
        f_id = f"F-{grp + 1:02d}"
        csv_lines.append(f"{f_id},Main Feeder {grp + 1},feeder,,{155 + grp * 20},{45 + grp * 8},480,3,0.9,true,0.88")
        for br in range(7):
            b_num = grp * 7 + br + 5
            csv_lines.append(f"B-{b_num:02d},Branch Circuit {b_num:02d},branch,{f_id},{22 + br * 5},{25 + br * 4},480,3,0.85,true,0.88")
        (ws_lv / f"panel_schedule_{grp + 1}.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    for idx in range(1, 27):
        (ws_lv / f"elec_sheet_{idx:02d}.txt").write_text(f"NEC 210.19 / 310.16 Electrical Sheet #{idx}: max vdrop <=3% / 5%.\n", encoding="utf-8")
    assert len(list(ws_lv.glob("*"))) == 30

    rt_lv = PLEHarnessRuntime(HarnessConfig(state_dir=tmp_path / "st_lv", model_api="huggingface/google/gemma-4-E2B-it"))
    await _run_ws_task(
        rt_lv,
        ws_lv,
        "showcase-c",
        "Design LV switchboard MSB-01 and size all 32 feeders and branch circuits with voltage-drop limits; "
        "write deliverables/lv_32_calc.json, deliverables/feeder_schedule.csv, and deliverables/lv_report.md.",
    )
    lv_calc = json.loads((ws_lv / "deliverables/lv_32_calc.json").read_text(encoding="utf-8"))
    sw = lv_calc["calculations"]["lv_switchboard_size"]
    assert sw["circuit_count"] == 32
    assert sw["overall_electrical_ok"] is True
    assert sw["max_combined_vdrop_pct"] <= 5.0
    assert sw["failed_circuits"] == []
    with (ws_lv / "deliverables/feeder_schedule.csv").open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 32

    # ------------------------------------------------------------------
    # (D) MECHANICAL SHOWCASE: Cooling-tower 25-yr LCC (50 input files)
    # ------------------------------------------------------------------
    ws_lcc = tmp_path / "task_d_cooling_lcc"
    ws_lcc.mkdir()
    (ws_lcc / "heat_rejection_spec.json").write_text(
        json.dumps(
            {
                "peak_heat_rejection_kw": 5600.0,
                "design_wet_bulb_c": 25.5,
                "required_approach_c": 3.8,
                "horizon_years": 25,
                "discount_rate": 0.06,
                "electricity_rate_usd_kwh": 0.125,
                "water_rate_usd_m3": 2.40,
            }
        ),
        encoding="utf-8",
    )
    (ws_lcc / "plant_options.csv").write_text(
        "\n".join(
            [
                "id,name,cell_count,cell_capacity_kw,approach_c,capex_usd,rated_fan_pump_kw,vfd,water_reuse_factor,annual_maint_usd,yr12_overhaul_usd",
                "OPT_NON_REDUNDANT,3-Cell Const Speed,3,1900,4.1,490000,185,false,1.0,24000,85000",
                "OPT_VFD_3P1,4-Cell VFD N+1 Plant,4,1950,3.5,640000,176,true,0.96,26500,72000",
                "OPT_LOW_APP_VFD,5-Cell Low-Approach VFD N+1,5,1520,2.8,780000,142,true,0.90,28000,65000",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    for idx in range(1, 49):
        (ws_lcc / f"vendor_cutsheet_{idx:02d}.txt").write_text(f"Cooling Tower Vendor Cutsheet & Tariff Note #{idx} (ASHRAE 90.1 / CTI STD-201).\n", encoding="utf-8")
    assert len(list(ws_lcc.glob("*"))) == 50

    rt_lcc = PLEHarnessRuntime(HarnessConfig(state_dir=tmp_path / "st_lcc", model_api="kaggle-hf/ple-cad-grpo-v1"))
    await _run_ws_task(
        rt_lcc,
        ws_lcc,
        "showcase-d",
        "Design heat-rejection cooling-tower plant for N+1 capacity and minimum 25-yr life-cycle cost (LCC); "
        "write deliverables/lcc_calc.json and deliverables/lcc_report.md.",
    )
    lcc_calc = json.loads((ws_lcc / "deliverables/lcc_calc.json").read_text(encoding="utf-8"))
    lcc = lcc_calc["calculations"]["cooling_tower_lcc_optimize"]
    assert lcc["overall_lcc_ok"] is True
    assert lcc["horizon_years"] == 25
    assert lcc["recommended_plant"]["feasible_hard_gate"] is True
    assert lcc["recommended_plant"]["id"] in ("OPT_VFD_3P1", "OPT_LOW_APP_VFD")
    assert (ws_lcc / "deliverables/routed_model.ifc").exists()


def test_huggingface_kaggle_provider_live_router_and_redis_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify HuggingFaceKaggleProvider hits OpenAI-compatible HF Router when token/URL given and caches via Redis+SQLite."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import threading
    from ple_harness.cache import HybridEncryptedCache, RedisL1Cache, SQLiteL2Store
    from ple_harness.models import HuggingFaceKaggleProvider
    from ple_harness.security import CryptoEnvelope

    calls = {"count": 0}

    class _FakeHFRouter(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            calls["count"] += 1
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            out = {
                "id": "chatcmpl-hf-1",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps({"ok": True, "hf_model": body["model"]})}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 22, "completion_tokens": 11},
            }
            raw = json.dumps(out).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeHFRouter)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        crypto = CryptoEnvelope(master_key=os.urandom(32))
        cache = HybridEncryptedCache(RedisL1Cache(crypto), SQLiteL2Store(tmp_path / "hf_cache.db", crypto))
        prov = resolve_model_provider(
            "huggingface/Qwen/Qwen2.5-Coder-3B-Instruct",
            cache=cache,
            base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            api_key="hf_test_dummy_token_only",
        )
        assert isinstance(prov, HuggingFaceKaggleProvider)
        msgs = [{"role": "user", "content": "Verify NEC 310.16 ampacity check."}]
        r1 = prov.chat(msgs, temperature=0.0, use_cache=True)
        r2 = prov.chat(msgs, temperature=0.0, use_cache=True)
        assert r1.provider == "huggingface-kaggle"
        assert "Qwen/Qwen2.5-Coder-3B-Instruct" in r1.text
        assert r1.raw.get("backend") == "huggingface-router"
        assert r2.text == r1.text
        assert calls["count"] == 1  # 2nd identical query served directly from Redis+SQLite encrypted cache!
    finally:
        srv.shutdown()
        srv.server_close()
