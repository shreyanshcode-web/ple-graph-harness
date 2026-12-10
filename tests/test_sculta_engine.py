from __future__ import annotations

import os
from pathlib import Path

from ple_harness.adapters import PLEMemoryMCPServer
from ple_harness.cache import HybridEncryptedCache, RedisL1Cache, SQLiteL2Store
from ple_harness.engineering.sculta_engine import (
    SCULTA_DISCIPLINE_TEMPLATES,
    ScultaSandboxRunner,
)
from ple_harness.memory import GraphMemoryTools, GraphMemoryUpdater, LocalTemporalGraph
from ple_harness.security import CryptoEnvelope, TamperEvidentAuditLedger


def test_sculta_sandbox_eval_exports_and_mcp(tmp_path: Path) -> None:
    crypto = CryptoEnvelope(master_key=os.urandom(32))
    cache = HybridEncryptedCache(RedisL1Cache(crypto), SQLiteL2Store(tmp_path / "sculta.db", crypto))
    audit = TamperEvidentAuditLedger(tmp_path / "sculta_audit.db", crypto)
    runner = ScultaSandboxRunner(sandbox_root=tmp_path / "sandbox", cache=cache, audit=audit)

    assert runner.is_available is True
    assert "sculta" in runner.version().lower()

    # Compile ALL 4 PLE discipline templates in strict watertight mode
    for disc, tpl in SCULTA_DISCIPLINE_TEMPLATES.items():
        res = runner.eval_script(tpl["code"], session_id=f"test_{disc}", strict=True, critique=True)
        assert res.ok is True, f"Template {disc} failed: {res.stderr}"
        assert res.diagnostics["all_watertight"] is True
        assert res.diagnostics["part_count"] >= 4
        assert {"glb", "step", "svg", "png"}.issubset(set(res.artifacts.keys()))
        assert runner.resolve_artifact_path(res.run_id, "scene.glb").stat().st_size > 100

    # Exercise MCP tool integration
    graph = LocalTemporalGraph("sculta_mcp_test", cache)
    mcp = PLEMemoryMCPServer(
        graph_tools=GraphMemoryTools(graph),
        updater=GraphMemoryUpdater(graph),
        audit=audit,
        sculta_runner=runner,
        session_id="mcp_sculta",
    )
    rpc_out = mcp.handle_rpc(
        {
            "jsonrpc": "2.0",
            "id": 99,
            "method": "tools/call",
            "params": {
                "name": "sculta_eval_3d",
                "arguments": {
                    "code": SCULTA_DISCIPLINE_TEMPLATES["structural"]["code"],
                    "strict": True,
                },
            },
        }
    )
    sc = rpc_out["result"]["structuredContent"]
    assert sc["ok"] is True
    assert sc["diagnostics"]["all_watertight"] is True
    assert audit.verify_chain()["valid"] is True
