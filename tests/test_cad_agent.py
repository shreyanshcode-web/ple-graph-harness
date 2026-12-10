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
