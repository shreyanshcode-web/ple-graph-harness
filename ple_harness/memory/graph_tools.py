"""Graph retrieval tools adapted from agent-users (InsightForge, PanoramaSearch, QuickSearch)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Protocol

from .embeddings import HybridLocalRanker
from .graph_engine import LocalTemporalGraph
from .models import EdgeInfo, InsightForgeResult, NodeInfo, PanoramaResult, SearchResult


class JSONChatModel(Protocol):
    def chat_json(self, messages: List[Dict[str, str]], **kwargs: Any) -> Dict[str, Any]: ...


class GraphMemoryTools:
    """High-level retrieval suite over LocalTemporalGraph with Redis/SQLite caching."""

    def __init__(
        self,
        graph: LocalTemporalGraph,
        *,
        model: Optional[JSONChatModel] = None,
    ) -> None:
        self.graph = graph
        self.model = model
        self.ranker = HybridLocalRanker()
        self._cache_ns = f"graph_query:{graph.graph_id}"

    def quick_search(
        self,
        query: str,
        *,
        limit: int = 10,
        include_superseded: bool = False,
        model_api: Optional[str] = None,
    ) -> SearchResult:
        """Fast hybrid BM25 + TF-IDF + Encrypted Vector DB cosine search across graph facts."""
        cache_key = {"op": "quick", "q": query, "limit": limit, "sup": include_superseded, "model": model_api or ""}
        cached = self.graph.cache.get(self._cache_ns, cache_key)
        if cached is not None:
            return SearchResult(**cached)

        edges = self.graph.get_all_edges()
        candidate_edges = [e for e in edges if include_superseded or e.is_active]
        edge_texts = [f"{e.source_node_name} {e.name} {e.target_node_name} {e.fact}" for e in candidate_edges]
        scored_edges = self.ranker.score_documents(query, edge_texts)

        facts: List[str] = []
        edges_out: List[Dict[str, Any]] = []
        seen_facts = set()

        for idx, score in scored_edges[:limit]:
            edge = candidate_edges[idx]
            if edge.fact not in seen_facts:
                facts.append(edge.fact)
                seen_facts.add(edge.fact)
            ed = edge.to_dict()
            ed["score"] = round(score, 4)
            edges_out.append(ed)

        nodes = self.graph.get_all_nodes()
        node_texts = [f"{n.name} {n.entity_type} {n.summary}" for n in nodes]
        scored_nodes = self.ranker.score_documents(query, node_texts)
        nodes_out: List[Dict[str, Any]] = []
        for idx, score in scored_nodes[:limit]:
            node = nodes[idx]
            nd = node.to_dict()
            nd["score"] = round(score, 4)
            nodes_out.append(nd)
            if node.summary and f"[{node.name}]: {node.summary}" not in seen_facts:
                facts.append(f"[{node.name}]: {node.summary}")
                seen_facts.add(f"[{node.name}]: {node.summary}")

        # Fuse dense Vector DB cosine nearest neighbors (partitioned per model or global)
        vec_store = getattr(self.graph, "vector_store", None)
        if vec_store is not None:
            vec_res = vec_store.search(query, model_api=model_api, top_k=max(3, limit // 2), min_score=0.14)
            for hit in vec_res.get("results", []):
                tag = f"[VectorDB:{hit['model_api']}|{hit['source_ref']} (cos={hit['score']})]: {hit['text'][:240]}"
                if tag not in seen_facts:
                    facts.append(tag)
                    seen_facts.add(tag)

        res = SearchResult(
            facts=facts,
            edges=edges_out,
            nodes=nodes_out,
            query=query,
            total_count=len(facts),
        )
        self.graph.cache.set(self._cache_ns, cache_key, res.to_dict())
        return res

    def panorama_search(
        self,
        query: str,
        *,
        include_expired: bool = True,
        limit: int = 50,
    ) -> PanoramaResult:
        """Broad bitemporal view separating currently valid facts from superseded revisions."""
        cache_key = {"op": "panorama", "q": query, "exp": include_expired, "limit": limit}
        cached = self.graph.cache.get(self._cache_ns, cache_key)
        if cached is not None:
            return PanoramaResult(
                query=cached["query"],
                all_nodes=[NodeInfo(**n) for n in cached["all_nodes"]],
                all_edges=[EdgeInfo(**e) for e in cached["all_edges"]],
                active_facts=cached["active_facts"],
                historical_facts=cached["historical_facts"],
                total_nodes=cached["total_nodes"],
                total_edges=cached["total_edges"],
                active_count=cached["active_count"],
                historical_count=cached["historical_count"],
            )

        all_nodes = self.graph.get_all_nodes()
        all_edges = self.graph.get_all_edges()

        active_edges = [e for e in all_edges if e.is_active and e.fact]
        hist_edges = [e for e in all_edges if not e.is_active and e.fact]

        active_scored = self.ranker.score_documents(query, [e.fact for e in active_edges])
        hist_scored = self.ranker.score_documents(query, [e.fact for e in hist_edges])

        if active_scored:
            active_facts = [active_edges[i].fact for i, _ in active_scored[:limit]]
        else:
            active_facts = [e.fact for e in active_edges[:limit]]

        if hist_scored:
            historical_facts = [
                f"[{hist_edges[i].valid_at} -> {hist_edges[i].invalid_at}] {hist_edges[i].fact}"
                for i, _ in hist_scored[:limit]
            ]
        else:
            historical_facts = [
                f"[{e.valid_at} -> {e.invalid_at}] {e.fact}" for e in hist_edges[:limit]
            ]

        res = PanoramaResult(
            query=query,
            all_nodes=all_nodes,
            all_edges=all_edges,
            active_facts=active_facts,
            historical_facts=historical_facts if include_expired else [],
            total_nodes=len(all_nodes),
            total_edges=len(all_edges),
            active_count=len(active_edges),
            historical_count=len(hist_edges),
        )
        self.graph.cache.set(self._cache_ns, cache_key, res.to_dict())
        return res

    def insight_forge(
        self,
        query: str,
        task_requirement: str = "",
        *,
        max_sub_queries: int = 5,
        model_api: Optional[str] = None,
    ) -> InsightForgeResult:
        """Deep multi-dimensional Graph + Vector DB retrieval with sub-query decomposition."""
        cache_key = {"op": "insight", "q": query, "req": task_requirement[:200], "n": max_sub_queries, "m": model_api or ""}
        cached = self.graph.cache.get(self._cache_ns, cache_key)
        if cached is not None:
            return InsightForgeResult(**cached)

        sub_queries = self._generate_sub_queries(query, task_requirement, max_sub_queries)

        all_facts: List[str] = []
        seen_facts = set()
        all_edges: List[Dict[str, Any]] = []
        entity_uuids = set()

        for sq in [*sub_queries, query]:
            sr = self.quick_search(sq, limit=12, include_superseded=False, model_api=model_api)
            for fact in sr.facts:
                if fact not in seen_facts:
                    all_facts.append(fact)
                    seen_facts.add(fact)
            for ed in sr.edges:
                all_edges.append(ed)
                if ed.get("source_node_uuid"):
                    entity_uuids.add(ed["source_node_uuid"])
                if ed.get("target_node_uuid"):
                    entity_uuids.add(ed["target_node_uuid"])

        # Collect node insights & chains
        entity_insights: List[Dict[str, Any]] = []
        for uid in entity_uuids:
            node = self.graph.get_node(uid)
            if node is None:
                continue
            rel_facts = [f for f in all_facts if node.name.lower() in f.lower()]
            entity_insights.append(
                {
                    "uuid": node.uuid,
                    "name": node.name,
                    "type": node.entity_type,
                    "summary": node.summary,
                    "related_facts": rel_facts,
                }
            )

        chains: List[str] = []
        seen_chains = set()
        for ed in all_edges:
            chain = f"{ed.get('source_node_name') or '?'} --[{ed.get('name')}]--> {ed.get('target_node_name') or '?'}"
            if chain not in seen_chains:
                seen_chains.add(chain)
                chains.append(chain)

        # Surface superseded warnings so agent never relies on outdated drawings/revs
        panorama = self.panorama_search(query, include_expired=True, limit=10)

        result = InsightForgeResult(
            query=query,
            task_requirement=task_requirement,
            sub_queries=sub_queries,
            semantic_facts=all_facts,
            entity_insights=entity_insights,
            relationship_chains=chains,
            superseded_warnings=panorama.historical_facts[:5],
            total_facts=len(all_facts),
            total_entities=len(entity_insights),
            total_relationships=len(chains),
        )
        self.graph.cache.set(self._cache_ns, cache_key, result.to_dict())
        return result

    def dependency_trace(self, entity_name: str, *, max_hops: int = 2) -> Dict[str, Any]:
        """Trace multi-hop neighborhood of an engineering entity (sheet, beam, code, param)."""
        node = self.graph.get_node_by_name(entity_name)
        if node is None:
            return {"entity": entity_name, "found": False, "hops": []}

        visited = {node.uuid}
        frontier = [node.uuid]
        traced_edges: List[Dict[str, Any]] = []

        for hop in range(1, max_hops + 1):
            next_frontier: List[str] = []
            for uid in frontier:
                for edge in self.graph.get_node_edges(uid):
                    traced_edges.append({**edge.to_dict(), "hop": hop})
                    other = edge.target_node_uuid if edge.source_node_uuid == uid else edge.source_node_uuid
                    if other not in visited:
                        visited.add(other)
                        next_frontier.append(other)
            frontier = next_frontier
            if not frontier:
                break

        return {
            "entity": node.name,
            "entity_type": node.entity_type,
            "found": True,
            "connected_nodes": len(visited) - 1,
            "edges": traced_edges,
        }

    def _generate_sub_queries(self, query: str, requirement: str, max_queries: int) -> List[str]:
        if self.model is not None:
            try:
                resp = self.model.chat_json(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Decompose this physical-engineering question into distinct retrieval sub-queries "
                                "covering: (1) drawing sheets/geometry, (2) building code clauses, "
                                "(3) numerical parameters & units, (4) revisions/constraints. "
                                'Return JSON: {"sub_queries": ["..."]}.'
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"Requirement: {requirement[:500]}\nQuestion: {query}\nCount: {max_queries}",
                        },
                    ],
                    temperature=0.2,
                )
                items = resp.get("sub_queries") or []
                cleaned = [str(x).strip() for x in items if str(x).strip()][:max_queries]
                if cleaned:
                    return cleaned
            except Exception:
                pass

        # Deterministic engineering decomposition fallback (zero tokens)
        tokens = [w for w in re.split(r"[^a-zA-Z0-9_\-]+", query) if len(w) > 2][:4]
        stem = " ".join(tokens) or query
        return [
            f"{stem} drawing sheet geometry coordinates",
            f"{stem} code clause standard requirement",
            f"{stem} parameter unit value specification",
            f"{stem} revision superseded addendum clash",
        ][:max_queries]
