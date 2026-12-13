from __future__ import annotations

import json
import os
import sqlite3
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
from ple_harness.engineering.sculta_engine import ScultaSandboxRunner
from ple_harness.memory import (
    EncryptedVectorStore,
    GraphMemoryTools,
    GraphMemoryUpdater,
    LocalTemporalGraph,
)
from ple_harness.models import MockEchoProvider
from ple_harness.security import CryptoEnvelope, TamperEvidentAuditLedger
from ple_harness.telemetry.api import TelemetryStateStore, start_telemetry_server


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


def test_encrypted_vector_store_partitioning_and_aead_encryption(tmp_path: Path) -> None:
    crypto = CryptoEnvelope(master_key=os.urandom(32))
    db_path = tmp_path / "vec_store.db"
    l2 = SQLiteL2Store(db_path, crypto)
    cache = HybridEncryptedCache(RedisL1Cache(crypto), l2)
    vec_store = EncryptedVectorStore(cache, dim=256)

    secret_note = "CONFIDENTIAL_BEAM_W18X40_SOFFIT_CLEARANCE_350MM"
    r1 = vec_store.upsert(
        f"Structural frame check: {secret_note} over chilled-water header.",
        model_api="google-cloud/gemini-4-hydrogen",
        namespace="structural_specs",
        discipline="structural",
        source_ref="S-201",
    )
    assert r1["status"] == "indexed"
    assert r1["dim"] == 256

    r_dup = vec_store.upsert(
        f"Structural frame check: {secret_note} over chilled-water header.",
        model_api="google-cloud/gemini-4-hydrogen",
        namespace="structural_specs",
        discipline="structural",
        source_ref="S-201",
    )
    assert r_dup["status"] == "duplicate_skipped"
    assert r_dup["vector_id"] == r1["vector_id"]

    r2 = vec_store.upsert(
        "Electrical LV feeder voltage drop 2.4% at 480V switchboard SB-MAIN.",
        model_api="google-cloud/claude-opus-5-5",
        namespace="electrical_specs",
        discipline="electrical",
        source_ref="E-401",
    )
    r3 = vec_store.upsert(
        "Cooling tower seismic base isolator spring stiffness 420 kN/m.",
        model_api="google-cloud/glm-5.2",
        namespace="mechanical_specs",
        discipline="mechanical",
        source_ref="M-101",
    )
    assert r2["status"] == "indexed" and r3["status"] == "indexed"

    # Raw SQLite inspection: encrypted payload must be AEAD ciphertext with zero plaintext leak
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute("SELECT model_api, encrypted_payload, vector_blob FROM vector_entries").fetchall()
    conn.close()
    assert len(rows) == 3
    assert all(str(r[1]).startswith(crypto.ENVELOPE_PREFIX) for r in rows)
    assert all(secret_note not in str(r[1]) for r in rows)

    # Model-partitioned k-NN search + Redis L1 cache hit check
    s1 = vec_store.search(
        "W18x40 soffit clearance chilled water header",
        model_api="google-cloud/gemini-4-hydrogen",
        top_k=5,
        min_score=0.05,
    )
    assert s1["cache_hit"] is False
    assert len(s1["results"]) == 1
    assert s1["results"][0]["model_api"] == "google-cloud/gemini-4-hydrogen"
    assert s1["results"][0]["source_ref"] == "S-201"

    s2 = vec_store.search(
        "W18x40 soffit clearance chilled water header",
        model_api="google-cloud/gemini-4-hydrogen",
        top_k=5,
        min_score=0.05,
    )
    assert s2["cache_hit"] is True

    # Cross-model search without model filter retrieves closest engineering record across models
    s_all = vec_store.search("480V switchboard electrical feeder", model_api=None, top_k=3, min_score=0.05)
    assert s_all["results"]
    assert s_all["results"][0]["model_api"] == "google-cloud/claude-opus-5-5"

    stats = vec_store.model_statistics()
    assert stats["total_vectors"] == 3
    assert stats["models"]["google-cloud/gemini-4-hydrogen"]["total_vectors"] == 1
    assert stats["models"]["google-cloud/claude-opus-5-5"]["total_vectors"] == 1
    assert stats["models"]["google-cloud/glm-5.2"]["total_vectors"] == 1


def test_graph_memory_model_nodes_and_vector_fusion(tmp_path: Path) -> None:
    crypto = CryptoEnvelope(master_key=os.urandom(32))
    cache = HybridEncryptedCache(RedisL1Cache(crypto), SQLiteL2Store(tmp_path / "graph_vec.db", crypto))
    vec_store = EncryptedVectorStore(cache, dim=256)
    graph = LocalTemporalGraph("model_mem_test", cache, vector_store=vec_store)
    updater = GraphMemoryUpdater(graph, default_model_api="google-cloud/gemini-4-hydrogen")
    tools = GraphMemoryTools(graph)

    updater.record_observation(
        source_ref="M-502",
        discipline="mechanical",
        action_type="SOLVER",
        content="Pump skid NPSHr 4.2m verified with seismic spring isolator deflection 18mm.",
        model_api="google-cloud/gemini-4-hydrogen",
    )
    updater.record_observation(
        source_ref="E-112",
        discipline="electrical",
        action_type="AUDIT",
        content="Transformer TX-2A efficiency 98.4% at 0.85 power factor per IEEE C57.",
        model_api="google-cloud/claude-opus-5-5",
    )
    flushed = updater.flush_now()
    assert flushed == 2

    # Check Model nodes and HARNESSED_BY_MODEL edges
    model_node = graph.get_node_by_name("Model:google-cloud/gemini-4-hydrogen")
    assert model_node is not None
    assert model_node.entity_type == "Model"

    model_edges = [e for e in graph.get_all_edges() if e.name == "HARNESSED_BY_MODEL"]
    assert len(model_edges) == 2

    # Hybrid search fuses Graph + per-model VectorDB facts
    sr = tools.quick_search("NPSHr pump skid isolator", limit=10, model_api="google-cloud/gemini-4-hydrogen")
    assert any("[VectorDB:google-cloud/gemini-4-hydrogen|" in f for f in sr.facts)

    insight = tools.insight_forge(
        "seismic spring isolator pump skid",
        task_requirement="verify pump NPSH",
        model_api="google-cloud/gemini-4-hydrogen",
    )
    assert insight.total_facts >= 1
    assert any("VectorDB:google-cloud/gemini-4-hydrogen" in f for f in insight.semantic_facts)

    m_stats = graph.model_statistics()
    assert "google-cloud/gemini-4-hydrogen" in m_stats["graph_models"]
    assert "google-cloud/claude-opus-5-5" in m_stats["graph_models"]
    assert m_stats["vector_db"]["total_vectors"] == 2


def test_redis_api_middleware_and_live_http_endpoints(tmp_path: Path) -> None:
    crypto = CryptoEnvelope(master_key=os.urandom(32))
    cache = HybridEncryptedCache(RedisL1Cache(crypto), SQLiteL2Store(tmp_path / "api_mw.db", crypto))
    vec_store = EncryptedVectorStore(cache, dim=256)
    graph = LocalTemporalGraph("api_mw_graph", cache, vector_store=vec_store)
    updater = GraphMemoryUpdater(graph, default_model_api="google-cloud/gemini-4-hydrogen")
    tools = GraphMemoryTools(graph)
    audit = TamperEvidentAuditLedger(tmp_path / "api_audit.db", crypto)
    api_cache = RedisAPICacheMiddleware(cache, audit=audit)
    state_store = TelemetryStateStore()
    state_store.model_api = "google-cloud/gemini-4-hydrogen"

    mcp = PLEMemoryMCPServer(
        graph_tools=tools,
        updater=updater,
        audit=audit,
        vector_store=vec_store,
        session_id="api-test",
    )
    sculta_runner = ScultaSandboxRunner(sandbox_root=tmp_path / "sculta_work", cache=cache, audit=audit)
    cad_agent = ScultaBuilderAgent(
        sculta=sculta_runner,
        model=MockEchoProvider("mock/ple-deterministic"),
        graph_tools=tools,
        updater=updater,
        audit=audit,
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
    )
    base_url = f"http://127.0.0.1:{server.server_address[1]}"

    try:
        # 1. Vector DB ingest via REST API
        status, _, ing = _http_json(
            f"{base_url}/api/vector/ingest",
            method="POST",
            payload={
                "model_api": "google-cloud/gemini-4-hydrogen",
                "discipline": "mechanical",
                "source_ref": "PUMP-BASIN-1",
                "text": "Submersible flood pump skid rated 120 L/s at 28m head inside concrete sump basin.",
            },
        )
        assert status == 200 and ing["status"] == "indexed"

        # 2. Vector Search through Redis API Cache Middleware (MISS then HIT)
        st1, h1, b1 = _http_json(
            f"{base_url}/api/vector/search",
            method="POST",
            payload={"query": "flood pump skid 120 L/s", "model_api": "google-cloud/gemini-4-hydrogen", "top_k": 5},
        )
        st2, h2, b2 = _http_json(
            f"{base_url}/api/vector/search",
            method="POST",
            payload={"query": "flood pump skid 120 L/s", "model_api": "google-cloud/gemini-4-hydrogen", "top_k": 5},
        )
        assert st1 == 200 and h1.get("x-ple-cache") == "MISS"
        assert st2 == 200 and h2.get("x-ple-cache") == "HIT"
        assert b1["results"] and b2["results"][0]["source_ref"] == "PUMP-BASIN-1"

        # 3. Autonomous Gemini 3D Agent route through Redis API Cache Middleware (MISS then HIT)
        agent_payload = {
            "prompt": "Build a flood basin pump skid and chilled water header pipe",
            "discipline": "mechanical",
            "mode": "append",
            "environment": "flood",
            "solver_profile": "unreal_chaos",
            "model": "google-cloud/gemini-4-hydrogen",
            "objects": [],
        }
        ga1, gh1, gb1 = _http_json(f"{base_url}/api/gemini-agent", method="POST", payload=agent_payload)
        ga2, gh2, gb2 = _http_json(f"{base_url}/api/gemini-agent", method="POST", payload=agent_payload)
        assert ga1 == 200 and gb1["ok"] is True and gh1.get("x-ple-cache") == "MISS"
        assert ga2 == 200 and gb2["ok"] is True and gh2.get("x-ple-cache") == "HIT"
        assert gh2.get("x-ple-model") == "google-cloud/gemini-4-hydrogen"

        # 4. Sculta Builder Agent route through Redis API Cache Middleware (MISS then HIT)
        sc_payload = {
            "prompt": "Add 2 meshing spur gears",
            "discipline": "mechanical",
            "mode": "append",
            "model_api": "google-cloud/gemini-4-hydrogen",
            "objects": [],
        }
        _, sh1, sb1 = _http_json(f"{base_url}/api/sculta/agent", method="POST", payload=sc_payload)
        _, sh2, sb2 = _http_json(f"{base_url}/api/sculta/agent", method="POST", payload=sc_payload)
        assert sb1["ok"] is True and sh1.get("x-ple-cache") == "MISS"
        assert sb2["ok"] is True and sh2.get("x-ple-cache") == "HIT"

        # 5. MCP Vector tools + read-only MCP Redis API cache
        _, _, mcp_ing = _http_json(
            f"{base_url}/api/mcp",
            method="POST",
            payload={
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {
                    "name": "vector_upsert",
                    "arguments": {
                        "model_api": "google-cloud/gemini-4-neon",
                        "discipline": "structural",
                        "source_ref": "S-305",
                        "text": "Post-tensioned concrete mat slab thickness 950mm for turbine hall.",
                    },
                },
            },
        )
        assert mcp_ing["result"]["structuredContent"]["status"] == "indexed"

        mcp_q = {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "vector_semantic_search",
                "arguments": {
                    "query": "post-tensioned mat slab turbine hall",
                    "model_api": "google-cloud/gemini-4-neon",
                },
            },
        }
        _, mh1, mb1 = _http_json(f"{base_url}/api/mcp", method="POST", payload=mcp_q)
        _, mh2, mb2 = _http_json(f"{base_url}/api/mcp", method="POST", payload=mcp_q)
        assert mh1.get("x-ple-cache") == "MISS"
        assert mh2.get("x-ple-cache") == "HIT"
        assert mb1["result"]["structuredContent"]["results"][0]["source_ref"] == "S-305"
        assert mb2["result"]["structuredContent"]["results"][0]["source_ref"] == "S-305"

        # 6. Aggregate /api/models/memory inspection
        _, _, mem_stats = _http_json(f"{base_url}/api/models/memory")
        assert mem_stats["ok"] is True
        assert mem_stats["redis_api_cache"]["api_hits"] >= 4
        assert mem_stats["vector_db"]["total_vectors"] >= 3
        assert "google-cloud/gemini-4-hydrogen" in mem_stats["vector_db"]["models"]
        assert "google-cloud/gemini-4-neon" in mem_stats["vector_db"]["models"]
    finally:
        server.shutdown()
        server.server_close()
