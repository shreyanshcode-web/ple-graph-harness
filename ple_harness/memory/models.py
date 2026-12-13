"""Data models for the local bitemporal engineering knowledge graph."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class NodeInfo:
    uuid: str
    name: str
    entity_type: str
    labels: List[str] = field(default_factory=list)
    summary: str = ""
    attributes: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "uuid": self.uuid,
            "name": self.name,
            "entity_type": self.entity_type,
            "labels": self.labels,
            "summary": self.summary,
            "attributes": self.attributes,
            "created_at": self.created_at,
        }

    def to_text(self) -> str:
        return f"Entity: {self.name} ({self.entity_type})\nSummary: {self.summary}"


@dataclass
class EdgeInfo:
    uuid: str
    name: str
    fact: str
    source_node_uuid: str
    target_node_uuid: str
    source_node_name: str = ""
    target_node_name: str = ""
    fact_key: Optional[str] = None
    created_at: str = field(default_factory=utc_now_iso)
    valid_at: Optional[str] = field(default_factory=utc_now_iso)
    invalid_at: Optional[str] = None
    expired_at: Optional[str] = None
    confidence: float = 1.0
    evidence: str = ""

    @property
    def is_expired(self) -> bool:
        return self.expired_at is not None

    @property
    def is_invalid(self) -> bool:
        return self.invalid_at is not None

    @property
    def is_active(self) -> bool:
        return not self.is_expired and not self.is_invalid

    def to_dict(self) -> Dict[str, Any]:
        return {
            "uuid": self.uuid,
            "name": self.name,
            "fact": self.fact,
            "source_node_uuid": self.source_node_uuid,
            "target_node_uuid": self.target_node_uuid,
            "source_node_name": self.source_node_name,
            "target_node_name": self.target_node_name,
            "fact_key": self.fact_key,
            "created_at": self.created_at,
            "valid_at": self.valid_at,
            "invalid_at": self.invalid_at,
            "expired_at": self.expired_at,
            "confidence": self.confidence,
            "evidence": self.evidence,
        }

    def to_text(self, include_temporal: bool = False) -> str:
        src = self.source_node_name or self.source_node_uuid[:8]
        tgt = self.target_node_name or self.target_node_uuid[:8]
        base = f"{src} --[{self.name}]--> {tgt} | {self.fact}"
        if include_temporal:
            status = "ACTIVE" if self.is_active else f"SUPERSEDED({self.invalid_at or self.expired_at})"
            base += f" [{status}]"
        return base


@dataclass
class EngineeringEpisode:
    """Temporal event/observation recorded during project ingestion or agent execution."""

    episode_id: str
    discipline: str
    action_type: str
    source_ref: str
    content: str
    model_api: str = "global"
    timestamp: str = field(default_factory=utc_now_iso)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_episode_text(self) -> str:
        return (
            f"[{self.timestamp}] [{self.model_api}] [{self.discipline}] [{self.action_type}] "
            f"({self.source_ref}): {self.content}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "discipline": self.discipline,
            "action_type": self.action_type,
            "source_ref": self.source_ref,
            "content": self.content,
            "model_api": self.model_api,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }


@dataclass
class SearchResult:
    facts: List[str]
    edges: List[Dict[str, Any]]
    nodes: List[Dict[str, Any]]
    query: str
    total_count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "facts": self.facts,
            "edges": self.edges,
            "nodes": self.nodes,
            "query": self.query,
            "total_count": self.total_count,
        }

    def to_text(self) -> str:
        lines = [f"Query: {self.query} ({self.total_count} hits)"]
        for idx, fact in enumerate(self.facts, 1):
            lines.append(f"{idx}. {fact}")
        return "\n".join(lines)


@dataclass
class InsightForgeResult:
    query: str
    task_requirement: str
    sub_queries: List[str]
    semantic_facts: List[str] = field(default_factory=list)
    entity_insights: List[Dict[str, Any]] = field(default_factory=list)
    relationship_chains: List[str] = field(default_factory=list)
    superseded_warnings: List[str] = field(default_factory=list)
    total_facts: int = 0
    total_entities: int = 0
    total_relationships: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "task_requirement": self.task_requirement,
            "sub_queries": self.sub_queries,
            "semantic_facts": self.semantic_facts,
            "entity_insights": self.entity_insights,
            "relationship_chains": self.relationship_chains,
            "superseded_warnings": self.superseded_warnings,
            "total_facts": self.total_facts,
            "total_entities": self.total_entities,
            "total_relationships": self.total_relationships,
        }

    def to_text(self) -> str:
        parts = [
            f"## InsightForge Engineering Analysis",
            f"Query: {self.query}",
            f"Sub-queries: {len(self.sub_queries)} | Facts: {self.total_facts} | Entities: {self.total_entities}",
        ]
        if self.superseded_warnings:
            parts.append("\n### Superseded / Revision Warnings")
            for w in self.superseded_warnings:
                parts.append(f"- [WARN] {w}")
        if self.semantic_facts:
            parts.append("\n### Verified Active Facts")
            for idx, fact in enumerate(self.semantic_facts, 1):
                parts.append(f"{idx}. {fact}")
        if self.relationship_chains:
            parts.append("\n### Dependency & Relation Chains")
            for chain in self.relationship_chains[:25]:
                parts.append(f"- {chain}")
        return "\n".join(parts)


@dataclass
class PanoramaResult:
    query: str
    all_nodes: List[NodeInfo] = field(default_factory=list)
    all_edges: List[EdgeInfo] = field(default_factory=list)
    active_facts: List[str] = field(default_factory=list)
    historical_facts: List[str] = field(default_factory=list)
    total_nodes: int = 0
    total_edges: int = 0
    active_count: int = 0
    historical_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "all_nodes": [n.to_dict() for n in self.all_nodes],
            "all_edges": [e.to_dict() for e in self.all_edges],
            "active_facts": self.active_facts,
            "historical_facts": self.historical_facts,
            "total_nodes": self.total_nodes,
            "total_edges": self.total_edges,
            "active_count": self.active_count,
            "historical_count": self.historical_count,
        }

    def to_text(self) -> str:
        parts = [
            f"## Panorama Temporal Graph View (query={self.query})",
            f"Nodes: {self.total_nodes} | Active facts: {self.active_count} | Historical/Superseded: {self.historical_count}",
        ]
        if self.active_facts:
            parts.append("\n### Current Valid Facts")
            for idx, f in enumerate(self.active_facts, 1):
                parts.append(f"{idx}. {f}")
        if self.historical_facts:
            parts.append("\n### Superseded / Historical Facts (DO NOT USE AS CURRENT)")
            for idx, f in enumerate(self.historical_facts, 1):
                parts.append(f"{idx}. {f}")
        return "\n".join(parts)
