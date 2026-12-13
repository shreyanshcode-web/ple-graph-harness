from __future__ import annotations

import os
from pathlib import Path

from ple_harness.adapters import PLEMemoryMCPServer
from ple_harness.cache import HybridEncryptedCache, RedisL1Cache, SQLiteL2Store
from ple_harness.engineering.cad_agent import ScultaBuilderAgent
from ple_harness.engineering.sculta_engine import ScultaSandboxRunner
from ple_harness.memory import GraphMemoryTools, GraphMemoryUpdater, LocalTemporalGraph
from ple_harness.models import MockEchoProvider
from ple_harness.security import CryptoEnvelope, TamperEvidentAuditLedger


def test_sculta_builder_agent_creates_verified_3d_objects(tmp_path: Path) -> None:
    crypto = CryptoEnvelope(master_key=os.urandom(32))
    cache = HybridEncryptedCache(RedisL1Cache(crypto), SQLiteL2Store(tmp_path / "cad.db", crypto))
    audit = TamperEvidentAuditLedger(tmp_path / "cad_audit.db", crypto)
    sculta = ScultaSandboxRunner(sandbox_root=tmp_path / "sandbox", cache=cache, audit=audit)
    graph = LocalTemporalGraph("cad_agent_test", cache)
    updater = GraphMemoryUpdater(graph)
    tools = GraphMemoryTools(graph)
    agent = ScultaBuilderAgent(
        sculta=sculta,
        model=MockEchoProvider(),
        graph_tools=tools,
        updater=updater,
        audit=audit,
    )

    # 1. Bolted Flange CSG build (replace)
    res_flange = agent.build_objects(
        prompt="Create a bolted mounting flange with 4 corner holes",
        discipline="mechanical",
        mode="replace",
        session_id="test_cad_1",
    )
    assert res_flange["ok"] is True
    assert len(res_flange["added_objects"]) == 1
    assert res_flange["sculta_result"]["ok"] is True
    assert res_flange["sculta_result"]["diagnostics"]["all_watertight"] is True

    # 2. Append 4 cooling tower cells cleanly
    res_ct = agent.build_objects(
        prompt="Add 4 cooling tower cells with chiller",
        discipline="mechanical",
        existing_objects=res_flange["objects"],
        mode="append",
        session_id="test_cad_1",
    )
    assert len(res_ct["added_objects"]) >= 5
    assert len(res_ct["objects"]) == len(res_flange["objects"]) + len(res_ct["added_objects"])
    assert res_ct["sculta_result"]["ok"] is True

    # 3. Verify via MCP sculta_agent_create_3d
    mcp = PLEMemoryMCPServer(
        graph_tools=tools,
        updater=updater,
        audit=audit,
        sculta_runner=sculta,
        cad_agent=agent,
        session_id="test_cad_mcp",
    )
    rpc = mcp.handle_rpc(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "sculta_agent_create_3d",
                "arguments": {"prompt": "Add 6 NFPA 13 sprinkler heads", "mode": "replace"},
            },
        }
    )
    assert rpc["result"]["structuredContent"]["ok"] is True
    assert len(rpc["result"]["structuredContent"]["added_objects"]) == 7
    assert audit.verify_chain()["valid"] is True


def test_cad_agent_autonomous_build_and_simulate_gemini_and_repair(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from ple_harness.models import GeminiProvider

    crypto = CryptoEnvelope(master_key=os.urandom(32))
    cache = HybridEncryptedCache(RedisL1Cache(crypto), SQLiteL2Store(tmp_path / "cad2.db", crypto))
    audit = TamperEvidentAuditLedger(tmp_path / "cad2_audit.db", crypto)
    sculta = ScultaSandboxRunner(sandbox_root=tmp_path / "sandbox2", cache=cache, audit=audit)
    graph = LocalTemporalGraph("cad_sim_test", cache)
    updater = GraphMemoryUpdater(graph)
    tools = GraphMemoryTools(graph)

    # 1. Mock Gemini Interactions API 3-turn loop:
    #    Turn 1 -> create floating steel beam above floor -> Turn 2 -> simulate_and_verify (catches UNSUPPORTED_FALL)
    #    -> Turn 3 -> create concrete support pedestal + re-verify -> overall_pass=True -> summary
    gemini = GeminiProvider("gemini-4-hydrogen", api_key="test-fake-gemini-key")
    call_idx = {"n": 0}

    def fake_create_interaction(**kwargs):
        call_idx["n"] += 1
        turn = call_idx["n"]
        if turn == 1:
            return SimpleNamespace(
                id="int_1",
                usage=SimpleNamespace(total_input_tokens=100, total_output_tokens=40, total_cached_tokens=0),
                steps=[
                    SimpleNamespace(
                        type="function_call",
                        id="fc_1",
                        name="create_objects",
                        arguments={
                            "objects": [
                                {
                                    "id": "ELEV_BEAM_1",
                                    "name": "Elevated Dynamic Steel Beam",
                                    "shape": "ibeam",
                                    "discipline": "structural",
                                    "body_type": "dynamic",
                                    "material_type": "steel",
                                    "min_xyz": [2.0, 2.0, 2.0],
                                    "max_xyz": [5.0, 2.4, 2.4],
                                }
                            ]
                        },
                    )
                ],
            )
        if turn == 2:
            return SimpleNamespace(
                id="int_2",
                usage=SimpleNamespace(total_input_tokens=120, total_output_tokens=30, total_cached_tokens=0),
                steps=[
                    SimpleNamespace(
                        type="function_call",
                        id="fc_2",
                        name="simulate_and_verify",
                        arguments={"steps": 120, "environment": "earth"},
                    )
                ],
            )
        if turn == 3:
            # Assert previous turn saw UNSUPPORTED_FALL in function_result!
            prev_payload = kwargs["input_payload"][0]["result"][0]["text"]
            assert "UNSUPPORTED_FALL" in prev_payload
            return SimpleNamespace(
                id="int_3",
                usage=SimpleNamespace(total_input_tokens=150, total_output_tokens=50, total_cached_tokens=10),
                steps=[
                    SimpleNamespace(
                        type="function_call",
                        id="fc_3",
                        name="create_objects",
                        arguments={
                            "objects": [
                                {
                                    "id": "PED_SUP_1",
                                    "name": "Concrete Support Pier",
                                    "shape": "box",
                                    "discipline": "civil",
                                    "body_type": "static",
                                    "material_type": "concrete",
                                    "min_xyz": [2.0, 0.0, 2.0],
                                    "max_xyz": [5.0, 1.98, 2.4],
                                }
                            ]
                        },
                    )
                ],
            )
        if turn == 4:
            return SimpleNamespace(
                id="int_4",
                usage=SimpleNamespace(total_input_tokens=160, total_output_tokens=20, total_cached_tokens=10),
                steps=[
                    SimpleNamespace(
                        type="function_call",
                        id="fc_4",
                        name="simulate_and_verify",
                        arguments={"steps": 120, "environment": "earth"},
                    )
                ],
            )
        return SimpleNamespace(
            id="int_5",
            output_text="Verified steel beam supported by concrete pier with zero clashes and stable physics.",
            usage=SimpleNamespace(total_input_tokens=170, total_output_tokens=25, total_cached_tokens=20),
            steps=[],
        )

    gemini.create_interaction = fake_create_interaction  # type: ignore[method-assign]
    agent = ScultaBuilderAgent(
        sculta=sculta,
        model=gemini,
        graph_tools=tools,
        updater=updater,
        audit=audit,
    )
    res = agent.build_and_simulate(
        prompt="Create an elevated steel beam, test it under gravity, and add concrete supports if it falls.",
        discipline="structural",
        mode="replace",
        session_id="test_gemini_sim_loop",
    )
    assert res["ok"] is True
    assert res["used_llm"] is True
    assert res["overall_pass"] is True
    assert len(res["added_objects"]) == 2
    assert any(t["tool"] == "simulate_and_verify" for t in res["trace"])
    assert res["usage"]["input_tokens"] > 0

    # 2. Verify offline deterministic closed-loop repair automatically catches & resolves floating dynamic drop
    offline_agent = ScultaBuilderAgent(
        sculta=sculta,
        model=MockEchoProvider(),
        graph_tools=tools,
        updater=updater,
        audit=audit,
    )
    offline_res = offline_agent.build_and_simulate(
        prompt="Create hydraulic box suspended at elevation",
        discipline="mechanical",
        existing_objects=[
            {
                "id": "FLOAT_BOX",
                "name": "Suspended Test Box",
                "shape": "box",
                "discipline": "mechanical",
                "body_type": "dynamic",
                "material_type": "steel",
                "min_xyz": [8.0, 2.5, 8.0],
                "max_xyz": [9.0, 3.3, 9.0],
            }
        ],
        mode="append",
        session_id="test_offline_repair",
    )
    assert offline_res["ok"] is True
    assert offline_res["used_llm"] is False
    assert offline_res["overall_pass"] is True
    assert any(t["tool"] == "autonomous_repair" for t in offline_res["trace"])
