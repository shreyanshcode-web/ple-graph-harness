"""Pre-submission engineering deliverable verification & self-audit gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..memory.graph_tools import GraphMemoryTools
from .solvers import detect_3d_clashes


@dataclass
class AuditIssue:
    severity: str  # ERROR | WARNING
    check: str
    detail: str


@dataclass
class VerificationReport:
    passed: bool
    score_estimate: float
    issues: List[AuditIssue] = field(default_factory=list)
    clash_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "score_estimate": self.score_estimate,
            "issues": [{"severity": i.severity, "check": i.check, "detail": i.detail} for i in self.issues],
            "clash_summary": self.clash_summary,
        }


_PLACEHOLDER_RE = re.compile(r"\b(TODO|TBD|FIXME|PLACEHOLDER|INSERT_VALUE)\b", re.IGNORECASE)


class EngineeringVerifier:
    """Runs multi-check physics, deliverable, and revision-consistency audits before `done`."""

    def __init__(self, graph_tools: GraphMemoryTools) -> None:
        self.graph_tools = graph_tools

    def verify(
        self,
        *,
        final_message: str,
        deliverable_texts: Dict[str, str],
        bim_elements: Optional[List[Dict[str, Any]]] = None,
    ) -> VerificationReport:
        issues: List[AuditIssue] = []

        if not final_message.strip() or len(final_message.strip()) < 20:
            issues.append(
                AuditIssue(
                    severity="ERROR",
                    check="final_summary",
                    detail="Final message is empty or too brief for rubric grading.",
                )
            )

        for fname, content in deliverable_texts.items():
            if not content.strip():
                issues.append(
                    AuditIssue(
                        severity="ERROR",
                        check="empty_deliverable",
                        detail=f"Deliverable '{fname}' is empty.",
                    )
                )
            elif _PLACEHOLDER_RE.search(content):
                issues.append(
                    AuditIssue(
                        severity="WARNING",
                        check="placeholder_markers",
                        detail=f"Deliverable '{fname}' contains unfinished TODO/TBD markers.",
                    )
                )

        # Cross-check against superseded revision values in temporal Graph Memory
        panorama = self.graph_tools.panorama_search(final_message[:120], include_expired=True, limit=20)
        combined_text = final_message + "\n" + "\n".join(deliverable_texts.values())
        for hist in panorama.historical_facts[:10]:
            # Extract value tokens from historical facts and warn if cited identically without context
            m = re.search(r"=\s*(-?\d+(?:\.\d+)?\s*[a-zA-Z/%]+)", hist)
            if m and m.group(1) in combined_text:
                issues.append(
                    AuditIssue(
                        severity="WARNING",
                        check="superseded_parameter_check",
                        detail=f"Deliverable references value '{m.group(1)}' from a superseded fact: {hist}",
                    )
                )

        clash_summary: Dict[str, Any] = {}
        if bim_elements:
            clash_summary = detect_3d_clashes(bim_elements)
            if not clash_summary["clash_free"]:
                issues.append(
                    AuditIssue(
                        severity="ERROR",
                        check="3d_bim_clash",
                        detail=f"Detected {clash_summary['hard_clash_count']} hard 3D BIM clashes.",
                    )
                )

        errors = sum(1 for i in issues if i.severity == "ERROR")
        warnings = sum(1 for i in issues if i.severity == "WARNING")
        score_est = max(0.0, 1.0 - 0.35 * errors - 0.08 * warnings)

        return VerificationReport(
            passed=(errors == 0),
            score_estimate=round(score_est, 3),
            issues=issues,
            clash_summary=clash_summary,
        )
