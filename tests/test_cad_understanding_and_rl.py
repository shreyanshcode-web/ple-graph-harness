from __future__ import annotations

import ast
import json
import os
import struct
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple

from ple_harness.adapters import PLEMemoryMCPServer
from ple_harness.cache import (
    HybridEncryptedCache,
    RedisAPICacheMiddleware,
    RedisL1Cache,
    SQLiteL2Store,
)
from ple_harness.engineering.cad_agent import ScultaBuilderAgent
from ple_harness.engineering.cad_understanding import (
    deep_parse_dxf,
    deep_parse_glb,
    deep_parse_ifc_step,
    deep_parse_obj,
    deep_parse_sculta_source,
    deep_parse_stl,
    encode_cad_context_for_model,
    extract_cad_state_features,
)
from ple_harness.engineering.parsers import parse_engineering_file
from ple_harness.engineering.sculta_engine import ScultaSandboxRunner
from ple_harness.memory import (
    EncryptedVectorStore,
    GraphMemoryTools,
    GraphMemoryUpdater,
    LocalTemporalGraph,
)
from ple_harness.models import MockEchoProvider
from ple_harness.rl import (
    CADRLPolicyEngine,
    KAGGLE_PRETRAINED_MODELS,
    compute_cad_rl_reward,
)
from ple_harness.security import CryptoEnvelope, TamperEvidentAuditLedger
from ple_harness.telemetry.api import TelemetryStateStore, start_telemetry_server


def _make_binary_cube_stl(size: float = 1.0) -> bytes:
    """Construct a closed watertight binary STL unit cube (12 triangles, volume = size^3)."""
    s = size
    verts = [
        (0, 0, 0), (s, 0, 0), (s, s, 0), (0, s, 0),
        (0, 0, s), (s, 0, s), (s, s, s), (0, s, s),
    ]
    # Outward CCW triangle vertex indices
    tris_idx = [
        (0, 2, 1), (0, 3, 2),  # bottom z=0
        (4, 5, 6), (4, 6, 7),  # top z=s
        (0, 1, 5), (0, 5, 4),  # front y=0
        (2, 3, 7), (2, 7, 6),  # back y=s
        (1, 2, 6), (1, 6, 5),  # right x=s
        (3, 0, 4), (3, 4, 7),  # left x=0
    ]
    buf = bytearray(b"PLE-BINARY-STL-TEST".ljust(80, b"\x00"))
    buf.extend(struct.pack("<I", len(tris_idx)))
    for i0, i1, i2 in tris_idx:
        v0, v1, v2 = verts[i0], verts[i1], verts[i2]
        buf.extend(struct.pack("<3f", 0.0, 0.0, 1.0))
        buf.extend(struct.pack("<3f", *v0))
        buf.extend(struct.pack("<3f", *v1))
        buf.extend(struct.pack("<3f", *v2))
        buf.extend(struct.pack("<H", 0))
    return bytes(buf)


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: Dict[str, Any] | None = None,
) -> Tuple[int, Dict[str, str], Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        body = json.loads(resp.read().decode("utf-8"))
        return int(resp.status), hdrs, body


def test_deep_cad_parsers_dxf_ifc_stl_obj_glb_sculta(tmp_path: Path) -> None:
    # 1. DXF with layers, coordinates, units, and code callouts
    dxf_txt = "\n".join([
        "0", "SECTION", "2", "ENTITIES",
        "0", "LINE", "8", "S-BEAM", "10", "0.0", "20", "2.0", "30", "3.4", "11", "10.0", "21", "2.0", "31", "3.8",
        "0", "LINE", "8", "M-DUCT", "10", "1.0", "20", "1.8", "30", "3.2", "11", "8.0", "21", "2.4", "31", "3.6",
        "0", "TEXT", "8", "ANNO", "10", "2.0", "20", "2.0", "1", "W18x40 AISC 360 TOS 3.80m / ASHRAE 90.1 145 GPM",
        "0", "ENDSEC", "0", "EOF",
    ])
    dxf_path = tmp_path / "mep_overlay.dxf"
    dxf_path.write_text(dxf_txt, encoding="utf-8")
    p_dxf = parse_engineering_file(dxf_path)
    assert p_dxf.kind == "dxf"
    assert "AISC 360" in p_dxf.structured["codes_detected"]
    assert len(p_dxf.bim_elements) == 2

    # 2. IFC4 with MILLI length units and 3D extruded beam & intersecting duct
    ifc_txt = "\n".join([
        "ISO-10303-21;",
        "HEADER;FILE_SCHEMA(('IFC4'));ENDSEC;",
        "DATA;",
        "#1=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);",
        "#10=IFCCARTESIANPOINT((5000.,2000.,3400.));",
        "#11=IFCAXIS2PLACEMENT3D(#10,$,$);",
        "#12=IFCLOCALPLACEMENT($,#11);",
        "#13=IFCRECTANGLEPROFILEDEF(.AREA.,'W18',$,300.,450.);",
        "#14=IFCEXTRUDEDAREASOLID(#13,#11,$,6000.);",
        "#15=IFCBEAM('B1',$,'Girder W18x40',$,$,#12,#14,$);",
        "#20=IFCCARTESIANPOINT((5000.,2000.,3500.));",
        "#21=IFCAXIS2PLACEMENT3D(#20,$,$);",
        "#22=IFCLOCALPLACEMENT($,#21);",
        "#23=IFCRECTANGLEPROFILEDEF(.AREA.,'Duct',$,900.,600.);",
        "#24=IFCEXTRUDEDAREASOLID(#23,#21,$,400.);",
        "#25=IFCDUCTSEGMENT('D1',$,'Supply Duct',$,$,#22,#24,$);",
        "ENDSEC;",
    ])
    ifc_path = tmp_path / "bay.ifc"
    ifc_path.write_text(ifc_txt, encoding="utf-8")
    p_ifc = parse_engineering_file(ifc_path)
    assert p_ifc.kind == "ifc"
    assert p_ifc.structured["length_unit_scale_m"] == 0.001
    assert p_ifc.structured["clash_report"]["hard_clash_count"] >= 1

    # 3. Binary watertight STL cube (2m x 2m x 2m -> 8.0 m3 volume)
    stl_bytes = _make_binary_cube_stl(2.0)
    stl_path = tmp_path / "pump_base.stl"
    stl_path.write_bytes(stl_bytes)
    p_stl = parse_engineering_file(stl_path)
    assert p_stl.kind == "stl"
    assert p_stl.structured["triangle_count"] == 12
    assert p_stl.structured["watertight"] is True
    assert abs(p_stl.structured["volume_m3"] - 8.0) < 0.01

    # 4. OBJ + GLB + Sculta + Context Encoder
    obj_res = deep_parse_obj("o BeamA\nv 0 0 0\nv 4 1 1\nf 1 2 1\n", "part.obj")
    assert obj_res["vertex_count"] == 2 and obj_res["bim_elements"][0]["max_xyz"] == [4.0, 1.0, 1.0]

    gltf_json = json.dumps({
        "nodes": [{"name": "Cooler", "mesh": 0, "translation": [1.0, 0.0, 2.0]}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "accessors": [{"min": [0, 0, 0], "max": [2, 3, 2]}],
    }).encode("utf-8")
    glb_bytes = struct.pack("<III", 0x46546C67, 2, 20 + len(gltf_json)) + struct.pack("<II", len(gltf_json), 0x4E4F534A) + gltf_json
    glb_res = deep_parse_glb(glb_bytes, "cooler.glb")
    assert glb_res["valid"] is True and glb_res["bim_elements"][0]["max_xyz"] == [3.0, 3.0, 4.0]

    sc_res = deep_parse_sculta_source("# gear\ng = gear(14, 0.5, 0.2)\nclearance(g, g)\n", "gear.sculta")
    assert sc_res["syntax_clean"] is True and sc_res["clearance_checks"] == 1

    # 5. Blender (.blend, .fbx, .dae, .gltf) & Unreal Engine (.t3d, .udatasmith, .usda, .uasset)
    from ple_harness.engineering.cad_understanding import (
        deep_parse_blend,
        deep_parse_dae,
        deep_parse_fbx,
        deep_parse_gltf_json,
        deep_parse_udatasmith,
        deep_parse_unreal_t3d,
        deep_parse_unreal_uasset,
        deep_parse_usd,
        export_scene_to_blender_py,
        export_scene_to_unreal_t3d,
    )

    blend_mock = b"BLENDER-v402" + b"\x00OBGirder_W18\x00" + b"\x00MECooling_Tower\x00"
    bl = deep_parse_blend(blend_mock, "facility.blend")
    assert bl["valid_blender_header"] is True and len(bl["bim_elements"]) == 2

    t3d_txt = export_scene_to_unreal_t3d(bl["bim_elements"], title="TestMap")
    t3d_res = deep_parse_unreal_t3d(t3d_txt, "TestMap.t3d")
    assert len(t3d_res["bim_elements"]) == 2

    py_script = export_scene_to_blender_py(bl["bim_elements"], title="TestBlend")
    assert "bpy.ops.mesh.primitive_cube_add" in py_script

    fbx_ascii = 'Model: 1, "Model::ChilledWaterPump", "Mesh" { Properties70: { P: "Lcl Translation", "Lcl Translation", "", "A", 200.0, 0.0, 300.0 } }'
    assert len(deep_parse_fbx(fbx_ascii.encode("utf-8"), "pump.fbx")["bim_elements"]) == 1

    dae_txt = '<COLLADA><library_visual_scenes><visual_scene><node name="SteelBeam"><translate>2 3 4</translate></node></visual_scene></library_visual_scenes></COLLADA>'
    assert len(deep_parse_dae(dae_txt, "beam.dae")["bim_elements"]) == 1

    dsm_txt = '<DatasmithUnrealScene><Actor name="MainDuct"><Transform tx="300" ty="200" tz="320" sx="2" sy="1" sz="0.5"/></Actor></DatasmithUnrealScene>'
    assert len(deep_parse_udatasmith(dsm_txt, "mep.udatasmith")["bim_elements"]) == 1

    usda_txt = '#usda 1.0\ndef Cube "Switchboard_MSB1" { double size = 1.5; double3 xformOp:translate = (2.0, 1.0, 1.5) }'
    assert len(deep_parse_usd(usda_txt.encode("utf-8"), "sub.usda")["bim_elements"]) == 1

    uasset_mock = b"\xC1\x83\x2A\x9E\x00\x00/Game/Facility/SM_ChillerTower\x00"
    ua = deep_parse_unreal_uasset(uasset_mock, "SM_ChillerTower.uasset")
    assert ua["valid_unreal_package"] is True and len(ua["bim_elements"]) == 1

    gltf_res = deep_parse_gltf_json(gltf_json.decode("utf-8"), "cooler.gltf")
    assert gltf_res["valid"] is True and len(gltf_res["bim_elements"]) == 1

    card = encode_cad_context_for_model(bim_elements=p_ifc.bim_elements, clash_report=p_ifc.structured["clash_report"], codes_detected=["AISC 360"], units_detected=["mm", "m"])
    assert "CRITICAL CLASHES DETECTED" in card
    state_vec = extract_cad_state_features(bim_elements=p_ifc.bim_elements, clash_report=p_ifc.structured["clash_report"], file_kinds=["ifc", "dxf", "stl"], units_detected=["m", "ft"])
    assert state_vec.shape == (32,) and state_vec[20] == 1.0  # mixed SI/Imperial unit risk flag set!


def test_grpo_rl_training_rewards_and_kaggle_bundle(tmp_path: Path) -> None:
    assert "google/gemma-4/Transformers/gemma-4-e2b-it" in KAGGLE_PRETRAINED_MODELS

    # Clashing beam/duct gets lower reward than rerouted clash-free assembly
    clashing = [
        {"id": "B1", "name": "Beam", "discipline": "structural", "category": "beam", "min_xyz": [0, 3.3, 0], "max_xyz": [10, 3.8, 1], "code_ref": "AISC 360"},
        {"id": "D1", "name": "Duct", "discipline": "mechanical", "category": "duct", "min_xyz": [2, 3.2, -1], "max_xyz": [4, 3.6, 2], "code_ref": "ASHRAE 90.1"},
    ]
    fixed = [
        clashing[0],
        {"id": "D1", "name": "Duct", "discipline": "mechanical", "category": "duct", "min_xyz": [2, 2.8, -1], "max_xyz": [4, 3.15, 2], "code_ref": "ASHRAE 90.1"},
    ]
    r_bad = compute_cad_rl_reward(candidate_objects=clashing, environment="earth")
    r_good = compute_cad_rl_reward(candidate_objects=fixed, environment="earth")
    assert r_bad["hard_gate_g"] == 0.0 and r_good["hard_gate_g"] == 1.0
    assert r_good["reward"] > r_bad["reward"]

    # Train GRPO policy from fresh random weights -> verify clean accuracy improvement
    eng = CADRLPolicyEngine()
    metrics = eng.train_grpo(corpus_count=150, epochs=64, group_size=4, lr=0.18, seed=42, reset_weights=True)
    assert metrics["post_accuracy"] > metrics["pre_accuracy"]
    assert metrics["mean_reward_post"] >= metrics["mean_reward_pre"]

    ckpt_path = eng.save_checkpoint(tmp_path / "test_policy.npz")
    eng2 = CADRLPolicyEngine(checkpoint_path=ckpt_path)
    rec = eng2.recommend_action(
        bim_elements=clashing,
        file_kinds=["ifc", "dxf"],
        codes_detected=["AISC 360", "ASHRAE 90.1"],
        instruction="Duct clashes with steel beam soffit",
        environment="earth",
    )
    assert rec["recommended_action"] == "reroute_below_soffit"
    assert rec["top_candidate"]["clash_free"] is True

    # Validate Kaggle notebook cells parse cleanly as valid Python
    nb_path = Path("kaggle/kernel/ple_cad_grpo_rl.ipynb")
    assert nb_path.exists()
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    for idx, cell in enumerate(nb_data["cells"]):
        if cell.get("cell_type") == "code":
            ast.parse("".join(cell["source"]), filename=f"cell_{idx}.py")


def test_cad_understanding_and_rl_http_api_and_mcp(tmp_path: Path) -> None:
    crypto = CryptoEnvelope(master_key=os.urandom(32))
    cache = HybridEncryptedCache(RedisL1Cache(crypto), SQLiteL2Store(tmp_path / "cad_rl.db", crypto))
    vec_store = EncryptedVectorStore(cache, dim=256)
    graph = LocalTemporalGraph("cad_rl_graph", cache, vector_store=vec_store)
    updater = GraphMemoryUpdater(graph, default_model_api="google-cloud/gemini-4-hydrogen")
    tools = GraphMemoryTools(graph)
    audit = TamperEvidentAuditLedger(tmp_path / "cad_rl_audit.db", crypto)
    api_cache = RedisAPICacheMiddleware(cache, audit=audit)
    rl_policy = CADRLPolicyEngine()
    state_store = TelemetryStateStore()

    sculta_runner = ScultaSandboxRunner(sandbox_root=tmp_path / "sculta", cache=cache, audit=audit)
    cad_agent = ScultaBuilderAgent(
        sculta=sculta_runner,
        model=MockEchoProvider("mock/ple-deterministic"),
        graph_tools=tools,
        updater=updater,
        audit=audit,
        rl_policy=rl_policy,
    )
    mcp = PLEMemoryMCPServer(
        graph_tools=tools,
        updater=updater,
        audit=audit,
        sculta_runner=sculta_runner,
        cad_agent=cad_agent,
        vector_store=vec_store,
        rl_policy=rl_policy,
        session_id="cad-rl-test",
    )

    server = start_telemetry_server(
        host="127.0.0.1",
        port=0,
        state_store=state_store,
        mcp_server=mcp,
        sculta_runner=sculta_runner,
        cad_agent=cad_agent,
        vector_store=vec_store,
        api_cache=api_cache,
        graph=graph,
        rl_policy=rl_policy,
    )
    base_url = f"http://127.0.0.1:{server.server_address[1]}"

    try:
        st_rl, _, body_rl = _http_json(f"{base_url}/api/rl/status")
        assert st_rl == 200 and body_rl["ok"] is True
        assert "google/gemma-4/Transformers/gemma-4-e2b-it" in body_rl["kaggle_models"]

        cad_payload = {
            "filename": "pump_skid.obj",
            "format": "obj",
            "content": "o PumpSkid\nv 2.0 0.1 2.0\nv 3.4 1.1 3.0\nf 1 2 1\n",
            "environment": "flood",
            "model_api": "google-cloud/gemini-4-hydrogen",
        }
        st1, h1, b1 = _http_json(f"{base_url}/api/cad/understand", method="POST", payload=cad_payload)
        st2, h2, b2 = _http_json(f"{base_url}/api/cad/understand", method="POST", payload=cad_payload)
        assert st1 == 200 and h1.get("x-ple-cache") == "MISS"
        assert st2 == 200 and h2.get("x-ple-cache") == "HIT"
        assert b1["bim_elements"] and "CANONICAL CAD" in b1["model_context_card"]
        assert b2["rl_recommendation"]["candidates"]

        # MCP cad_deep_inspect & rl_policy_optimize tools work via /api/mcp
        _, mh1, mb1 = _http_json(
            f"{base_url}/api/mcp",
            method="POST",
            payload={
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {
                    "name": "rl_policy_optimize",
                    "arguments": {"elements": b1["bim_elements"], "environment": "flood"},
                },
            },
        )
        assert mh1.get("x-ple-cache") == "MISS"
        assert mb1["result"]["structuredContent"]["candidates"]
    finally:
        server.shutdown()
        server.server_close()
