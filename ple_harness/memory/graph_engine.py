"""Local bitemporal knowledge graph engine backed by NetworkX, Redis L1, and encrypted SQLite L2."""

from __future__ import annotations

import threading
import uuid
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from ..cache.hybrid_cache import HybridEncryptedCache
from ..security.crypto import sha256_digest
from .models import EdgeInfo, EngineeringEpisode, NodeInfo, utc_now_iso
from .ontology import ENGINEERING_ONTOLOGY, EngineeringFactExtractor


class LocalTemporalGraph:
    """Thread-safe local knowledge graph replacing cloud-only Zep dependency."""

    def __init__(
        self,
        graph_id: str,
        cache: HybridEncryptedCache,
        *,
        name: str = "PLE Engineering Graph",
        vector_store: Optional[Any] = None,
    ) -> None:
        self.graph_id = graph_id
        self.name = name
        self.cache = cache
        self.l2 = cache.l2
        self.vector_store = vector_store
        self._lock = threading.RLock()
        self._nx = nx.MultiDiGraph()
        self._nodes: Dict[str, NodeInfo] = {}
        self._name_to_uuid: Dict[str, str] = {}
        self._edges: Dict[str, EdgeInfo] = {}
        self._extractor = EngineeringFactExtractor()

        self.l2.save_graph_meta(graph_id, name, utc_now_iso(), ENGINEERING_ONTOLOGY)
        self._load_existing()

    def _load_existing(self) -> None:
        with self._lock:
            for nd in self.l2.load_graph_nodes(self.graph_id):
                node = NodeInfo(**nd)
                self._nodes[node.uuid] = node
                self._name_to_uuid[node.name.lower()] = node.uuid
                self._nx.add_node(node.uuid, name=node.name, entity_type=node.entity_type)

            for ed in self.l2.load_graph_edges(self.graph_id):
                edge = EdgeInfo(**ed)
                self._edges[edge.uuid] = edge
                self._nx.add_edge(
                    edge.source_node_uuid,
                    edge.target_node_uuid,
                    key=edge.uuid,
                    relation=edge.name,
                    active=edge.is_active,
                )

    def upsert_node(
        self,
        name: str,
        entity_type: str = "EngineeringEntity",
        *,
        summary: str = "",
        attributes: Optional[Dict[str, Any]] = None,
        labels: Optional[List[str]] = None,
    ) -> NodeInfo:
        norm_key = name.strip().lower()
        with self._lock:
            existing_uuid = self._name_to_uuid.get(norm_key)
            if existing_uuid and existing_uuid in self._nodes:
                node = self._nodes[existing_uuid]
                if summary and summary not in node.summary:
                    node.summary = f"{node.summary}\n{summary}".strip() if node.summary else summary
                if attributes:
                    node.attributes.update(attributes)
                if entity_type != "EngineeringEntity" and entity_type not in node.labels:
                    node.entity_type = entity_type
                    node.labels.append(entity_type)
            else:
                node_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{self.graph_id}:{norm_key}"))
                lbls = list(dict.fromkeys(["Entity", entity_type, *(labels or [])]))
                node = NodeInfo(
                    uuid=node_uuid,
                    name=name.strip(),
                    entity_type=entity_type,
                    labels=lbls,
                    summary=summary,
                    attributes=dict(attributes or {}),
                )
                self._nodes[node_uuid] = node
                self._name_to_uuid[norm_key] = node_uuid
                self._nx.add_node(node_uuid, name=node.name, entity_type=node.entity_type)

            self.l2.save_node(
                self.graph_id,
                node.uuid,
                node.name,
                node.entity_type,
                node.created_at,
                node.to_dict(),
            )
            return node

    def add_edge(
        self,
        *,
        source_name: str,
        target_name: str,
        relation: str,
        fact: str,
        source_type: str = "EngineeringEntity",
        target_type: str = "EngineeringEntity",
        fact_key: Optional[str] = None,
        supersedes_previous: bool = False,
        confidence: float = 1.0,
        evidence: str = "",
    ) -> EdgeInfo:
        now = utc_now_iso()
        with self._lock:
            src_node = self.upsert_node(source_name, source_type)
            tgt_node = self.upsert_node(target_name, target_type)

            if supersedes_previous and fact_key:
                self.supersede_edges_for_key(fact_key, reason_ts=now)

            # Avoid duplicate identical active fact edges
            for existing in self._edges.values():
                if (
                    existing.is_active
                    and existing.source_node_uuid == src_node.uuid
                    and existing.target_node_uuid == tgt_node.uuid
                    and existing.name == relation
                    and existing.fact == fact
                ):
                    return existing

            edge_uuid = str(uuid.uuid4())
            edge = EdgeInfo(
                uuid=edge_uuid,
                name=relation,
                fact=fact,
                source_node_uuid=src_node.uuid,
                target_node_uuid=tgt_node.uuid,
                source_node_name=src_node.name,
                target_node_name=tgt_node.name,
                fact_key=fact_key,
                created_at=now,
                valid_at=now,
                confidence=confidence,
                evidence=evidence,
            )
            self._edges[edge_uuid] = edge
            self._nx.add_edge(
                src_node.uuid,
                tgt_node.uuid,
                key=edge_uuid,
                relation=relation,
                active=True,
            )
            self.l2.save_edge(
                self.graph_id,
                edge.uuid,
                edge.name,
                edge.source_node_uuid,
                edge.target_node_uuid,
                edge.valid_at,
                edge.invalid_at,
                edge.expired_at,
                edge.created_at,
                edge.to_dict(),
            )
            self._invalidate_query_cache()
            return edge

    def supersede_edges_for_key(self, fact_key: str, *, reason_ts: Optional[str] = None) -> int:
        """Mark prior active edges sharing `fact_key` as superseded (`invalid_at`)."""
        ts = reason_ts or utc_now_iso()
        count = 0
        with self._lock:
            for edge in self._edges.values():
                if edge.fact_key == fact_key and edge.is_active:
                    edge.invalid_at = ts
                    edge.expired_at = ts
                    if self._nx.has_edge(edge.source_node_uuid, edge.target_node_uuid, key=edge.uuid):
                        self._nx[edge.source_node_uuid][edge.target_node_uuid][edge.uuid]["active"] = False
                    self.l2.save_edge(
                        self.graph_id,
                        edge.uuid,
                        edge.name,
                        edge.source_node_uuid,
                        edge.target_node_uuid,
                        edge.valid_at,
                        edge.invalid_at,
                        edge.expired_at,
                        edge.created_at,
                        edge.to_dict(),
                    )
                    count += 1
        if count:
            self._invalidate_query_cache()
        return count

    def add_episode(self, episode: EngineeringEpisode) -> Dict[str, Any]:
        """Ingest an engineering episode, deduplicate by content hash, and extract facts."""
        ep_text = episode.to_episode_text()
        content_hash = sha256_digest(ep_text)

        if self.l2.episode_exists_by_hash(self.graph_id, content_hash):
            return {"status": "duplicate_skipped", "episode_id": episode.episode_id, "edges_added": 0}

        self.l2.save_episode(
            self.graph_id,
            episode.episode_id,
            episode.source_ref,
            content_hash,
            episode.timestamp,
            episode.to_dict(),
        )

        # Ensure a node exists for the source reference itself AND link the harnessing model
        model_id = str(getattr(episode, "model_api", "global") or "global")
        self.upsert_node(
            episode.source_ref,
            "Deliverable",
            summary=episode.content[:400],
            attributes={"discipline": episode.discipline, "action_type": episode.action_type, "model_api": model_id},
        )
        self.add_edge(
            source_name=episode.source_ref,
            target_name=f"Model:{model_id}",
            relation="HARNESSED_BY_MODEL",
            fact=f"{episode.source_ref} [{episode.action_type}] harnessed by {model_id}",
            source_type="Deliverable",
            target_type="Model",
            evidence=episode.source_ref,
        )

        # Dual-index every graph episode into persistent AEAD-encrypted Vector DB partitioned per model
        vec_res = None
        if self.vector_store is not None and episode.content.strip():
            vec_res = self.vector_store.upsert(
                episode.content,
                model_api=model_id,
                namespace=episode.action_type.lower(),
                discipline=episode.discipline,
                source_ref=episode.source_ref,
                metadata={"graph_id": self.graph_id, "episode_id": episode.episode_id, **episode.metadata},
            )

        extracted = self._extractor.extract(episode.source_ref, episode.content)
        added_edges = 0
        for item in extracted:
            self.add_edge(
                source_name=item.source_name,
                target_name=item.target_name,
                relation=item.relation,
                fact=item.fact_text,
                source_type=item.source_type,
                target_type=item.target_type,
                fact_key=item.fact_key,
                supersedes_previous=item.supersedes_previous,
                evidence=episode.source_ref,
            )
            added_edges += 1

        # Always store a summary episode edge if no structured regex fact triggered
        if added_edges == 0 and episode.content.strip():
            self.add_edge(
                source_name=episode.source_ref,
                target_name=f"Discipline:{episode.discipline}",
                relation="OBSERVED_IN",
                fact=ep_text[:600],
                source_type="Deliverable",
                target_type="EngineeringEntity",
                evidence=episode.source_ref,
            )
            added_edges += 1

        self._invalidate_query_cache()
        return {
            "status": "ingested",
            "episode_id": episode.episode_id,
            "model_api": model_id,
            "edges_added": added_edges,
            "vector_status": vec_res["status"] if vec_res else None,
        }

    def get_all_nodes(self) -> List[NodeInfo]:
        with self._lock:
            return list(self._nodes.values())

    def get_all_edges(self) -> List[EdgeInfo]:
        with self._lock:
            return list(self._edges.values())

    def get_node_by_name(self, name: str) -> Optional[NodeInfo]:
        with self._lock:
            uid = self._name_to_uuid.get(name.strip().lower())
            return self._nodes.get(uid) if uid else None

    def get_node(self, node_uuid: str) -> Optional[NodeInfo]:
        with self._lock:
            return self._nodes.get(node_uuid)

    def get_node_edges(self, node_uuid: str) -> List[EdgeInfo]:
        with self._lock:
            return [
                e
                for e in self._edges.values()
                if e.source_node_uuid == node_uuid or e.target_node_uuid == node_uuid
            ]

    def shortest_reasoning_paths(self, source_uuid: str, target_uuid: str, max_hops: int = 3) -> List[List[str]]:
        with self._lock:
            if source_uuid not in self._nx or target_uuid not in self._nx:
                return []
            undirected = self._nx.to_undirected()
            try:
                paths = list(nx.all_simple_paths(undirected, source_uuid, target_uuid, cutoff=max_hops))
                return paths[:10]
            except nx.NetworkXNoPath:
                return []

    def statistics(self) -> Dict[str, Any]:
        with self._lock:
            active_edges = sum(1 for e in self._edges.values() if e.is_active)
            superseded_edges = len(self._edges) - active_edges
            entity_counts: Dict[str, int] = {}
            for node in self._nodes.values():
                entity_counts[node.entity_type] = entity_counts.get(node.entity_type, 0) + 1
            return {
                "graph_id": self.graph_id,
                "total_nodes": len(self._nodes),
                "total_edges": len(self._edges),
                "active_edges": active_edges,
                "superseded_edges": superseded_edges,
                "entity_types": entity_counts,
            }

    def export_visualization_graph(self) -> Dict[str, Any]:
        """Export nodes and bitemporal edges for Three.js 3D force-directed graph visualization."""
        with self._lock:
            degrees = dict(self._nx.degree())
            nodes_out = []
            for n in self._nodes.values():
                nodes_out.append(
                    {
                        "id": n.uuid,
                        "name": n.name,
                        "entity_type": n.entity_type,
                        "summary": n.summary[:300],
                        "degree": degrees.get(n.uuid, 1),
                        "attributes": n.attributes,
                    }
                )
            edges_out = []
            for e in self._edges.values():
                edges_out.append(
                    {
                        "id": e.uuid,
                        "source": e.source_node_uuid,
                        "target": e.target_node_uuid,
                        "relation": e.name,
                        "fact": e.fact,
                        "active": e.is_active,
                        "valid_at": e.valid_at,
                        "invalid_at": e.invalid_at,
                    }
                )
            return {
                "graph_id": self.graph_id,
                "stats": self.statistics(),
                "nodes": nodes_out,
                "edges": edges_out,
            }

    def model_statistics(self) -> Dict[str, Any]:
        """Summarize Graph nodes/edges and paired Vector DB counts partitioned per model."""
        with self._lock:
            per_model: Dict[str, Dict[str, Any]] = {}
            for edge in self._edges.values():
                if edge.name == "HARNESSED_BY_MODEL" and edge.target_node_name.startswith("Model:"):
                    m_name = edge.target_node_name.removeprefix("Model:")
                    bucket = per_model.setdefault(m_name, {"graph_links": 0, "sources": []})
                    bucket["graph_links"] += 1
                    if edge.source_node_name not in bucket["sources"] and len(bucket["sources"]) < 15:
                        bucket["sources"].append(edge.source_node_name)
        vec_stats = self.vector_store.model_statistics() if self.vector_store is not None else {"total_vectors": 0, "models": {}}
        return {
            "graph_id": self.graph_id,
            "graph_models": per_model,
            "vector_db": vec_stats,
        }

    def _invalidate_query_cache(self) -> None:
        self.cache.invalidate_namespace(f"graph_query:{self.graph_id}")
