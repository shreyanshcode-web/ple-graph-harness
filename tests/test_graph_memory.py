from __future__ import annotations

import os
from pathlib import Path

from ple_harness.cache import HybridEncryptedCache, RedisL1Cache, SQLiteL2Store
from ple_harness.memory import GraphMemoryTools, GraphMemoryUpdater, LocalTemporalGraph
from ple_harness.security import CryptoEnvelope


def test_temporal_graph_memory_insight_forge_and_panorama(tmp_path: Path) -> None:
    crypto = CryptoEnvelope(master_key=os.urandom(32))
    l1 = RedisL1Cache(crypto)
    l2 = SQLiteL2Store(tmp_path / "graph.db", crypto)
    cache = HybridEncryptedCache(l1, l2)
    graph = LocalTemporalGraph("test_ple_graph", cache)
    updater = GraphMemoryUpdater(graph, batch_size=2)
    tools = GraphMemoryTools(graph)

    # Ingest Rev A baseline
    updater.record_observation(
        action_type="INGEST_FILE",
        source_ref="Sheet_M201_RevA.txt",
        content="Sheet M-201 specifies chilled_water_flow = 120 GPM per ASHRAE 90.1 and girder W24x68 on Sheet S-102.",
    )
    updater.flush_now()

    # Ingest Rev B addendum that supersedes chilled_water_flow
    updater.record_observation(
        action_type="REVISION_UPDATE",
        source_ref="Addendum_2_RevB.txt",
        content="Revision B supersedes Rev A: chilled_water_flow = 145 GPM on Sheet M-201.",
    )
    updater.flush_now()

    panorama = tools.panorama_search("chilled_water_flow GPM", include_expired=True)
    assert any("145 GPM" in f for f in panorama.active_facts)
    assert any("120 GPM" in f for f in panorama.historical_facts)

    insight = tools.insight_forge("What is the chilled water flow on Sheet M-201?", "Verify HVAC capacity")
    assert insight.total_facts >= 1
    assert any("120 GPM" in w for w in insight.superseded_warnings)

    quick = tools.quick_search("ASHRAE 90.1")
    assert quick.total_count >= 1

    trace = tools.dependency_trace("Sheet M-201", max_hops=2)
    assert trace["found"] is True
    assert trace["connected_nodes"] >= 1

    viz = graph.export_visualization_graph()
    assert len(viz["nodes"]) >= 3
    assert len(viz["edges"]) >= 3
