"""Physical-engineering domain ontology and deterministic zero-token entity/fact extractor."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


ENGINEERING_ONTOLOGY: Dict[str, Any] = {
    "entity_types": [
        {"name": "DrawingSheet", "description": "CAD/PDF sheet reference (e.g. S-101, M-204, E-301)"},
        {"name": "StructuralMember", "description": "Beams, columns, shear walls, slabs, footings"},
        {"name": "MEPElement", "description": "Chilled-water pipes, HVAC ducts, sprinklers, dampers"},
        {"name": "ElectricalElement", "description": "Panels, feeders, transformers, circuits, grounding"},
        {"name": "CodeClause", "description": "Standard or building code clause (ACI, AISC, ASCE, ASHRAE, NEC, NFPA, IBC)"},
        {"name": "SoilStratum", "description": "Geotechnical layer, boring log, bearing capacity"},
        {"name": "Parameter", "description": "Physical parameter with numerical value and units"},
        {"name": "ClashEvent", "description": "Spatial clearance violation or cross-discipline interference"},
        {"name": "Deliverable", "description": "Target output artifact (IFC4, calculation memo, BOM, report)"},
        {"name": "Model", "description": "AI foundation model (e.g. google-cloud/gemini-4-hydrogen, claude-opus-5-5) harnessing this data"},
        {"name": "EngineeringEntity", "description": "Fallback generic physical engineering entity"},
    ],
    "edge_types": [
        "LOCATED_ON_SHEET",
        "REFERENCES_CODE",
        "CONFLICTS_WITH",
        "DEPENDS_ON",
        "SUPERSEDES",
        "SATISFIES",
        "VIOLATES",
        "SPECIFIES_PARAM",
        "CONNECTS_TO",
        "OUTPUTS_TO",
        "HARNESSED_BY_MODEL",
    ],
}


@dataclass
class ExtractedFact:
    source_name: str
    source_type: str
    relation: str
    target_name: str
    target_type: str
    fact_text: str
    fact_key: Optional[str] = None
    supersedes_previous: bool = False
    attributes: Optional[Dict[str, Any]] = None


_SHEET_RE = re.compile(r"\b(?:Sheet|Dwg|Drawing)?\s*([ASMECG]-\d{2,4}(?:\.\d+)?)\b", re.IGNORECASE)
_CODE_RE = re.compile(
    r"\b((?:ACI|AISC|ASCE|ASHRAE|NFPA|NEC|IBC|ASTM|ANSI|IEEE)\s*[\d\.]+(?:-\d{2,4})?(?:\s*(?:Section|Sec\.|Clause|Table|§)\s*[\d\.A-Za-z]+)?)",
    re.IGNORECASE,
)
_STEEL_SECTION_RE = re.compile(r"\b(W\d{1,2}x\d{2,3}|HSS\s*\d+x\d+x[\d/\.]+|C\d{1,2}x\d{1,2}(?:\.\d+)?)\b")
_PARAM_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_\-]+(?:\s+[A-Za-z0-9_\-]+){0,3})\s*(?:=|:)\s*(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(kips?|kip|psf|psi|ksi|kPa|MPa|GPa|mm|cm|m|ft|in|CFM|GPM|kW|MW|kVA|V|A|Hz|BTU/h|tons?|degF|degC|°C|°F|%)\b",
    re.IGNORECASE,
)
_REVISION_RE = re.compile(
    r"\b(rev(?:ision)?\s*[A-Z0-9]+|addendum\s*\d+|supersedes?|revised|updated)\b",
    re.IGNORECASE,
)


_STOP_BOUNDARY_RE = re.compile(
    r"^.*\b(?:specifies|specified|requires|required|sets|set|defines|defined|is|are|has|have|with|for|of|the|a|an|and|or|[ASMECG]-\d{2,4})\s+",
    re.IGNORECASE,
)


def _normalize_param_name(raw_param: str) -> str:
    cleaned = re.sub(r"\s+", " ", raw_param).strip()
    cleaned = _STOP_BOUNDARY_RE.sub("", cleaned).strip()
    return cleaned


class EngineeringFactExtractor:
    """Deterministic zero-cost engineering fact and ontology extractor.

    Extracts drawing sheets, code clauses, structural shapes, physical parameters
    with units, and revision/supersession markers from raw engineering text.
    """

    @staticmethod
    def infer_discipline(source_ref: str, text: str) -> str:
        combined = f"{source_ref} {text[:400]}".lower()
        if any(k in combined for k in ("shear wall", "beam", "column", "rebar", "aisc", "aci", "w14", "seismic", "s-1", "s-2")):
            return "structural"
        if any(k in combined for k in ("soil", "boring", "footing", "settlement", "clay", "stormwater", "grading", "civil", "astm d")):
            return "civil"
        if any(k in combined for k in ("transformer", "feeder", "panel", "480v", "nec ", "ampacity", "short circuit", "breaker")):
            return "electrical"
        if any(k in combined for k in ("chilled water", "chw", "duct", "hvac", "sprinkler", "ashrae", "nfpa 13", "cooling tower", "cfm", "gpm")):
            return "mechanical"
        return "general_engineering"

    def extract(self, source_ref: str, text: str) -> List[ExtractedFact]:
        """Extract structured engineering nodes & temporal edges from a text chunk."""
        facts: List[ExtractedFact] = []
        if not text.strip():
            return facts

        doc_node = source_ref
        is_revision = bool(_REVISION_RE.search(text))

        # 1. Drawing Sheets
        sheets = list(dict.fromkeys(m.group(1).upper() for m in _SHEET_RE.finditer(text)))
        for sheet in sheets[:8]:
            facts.append(
                ExtractedFact(
                    source_name=doc_node,
                    source_type="Deliverable",
                    relation="LOCATED_ON_SHEET",
                    target_name=f"Sheet {sheet}",
                    target_type="DrawingSheet",
                    fact_text=f"{doc_node} references Drawing Sheet {sheet}.",
                )
            )

        # 2. Building Codes & Standards
        codes = list(dict.fromkeys(re.sub(r"\s+", " ", m.group(1)).strip() for m in _CODE_RE.finditer(text)))
        for code in codes[:8]:
            facts.append(
                ExtractedFact(
                    source_name=doc_node,
                    source_type="Deliverable",
                    relation="REFERENCES_CODE",
                    target_name=code,
                    target_type="CodeClause",
                    fact_text=f"{doc_node} cites code standard {code}.",
                )
            )

        # 3. Structural Profiles
        shapes = list(dict.fromkeys(m.group(1) for m in _STEEL_SECTION_RE.finditer(text)))
        for shape in shapes[:8]:
            facts.append(
                ExtractedFact(
                    source_name=shape,
                    source_type="StructuralMember",
                    relation="LOCATED_ON_SHEET" if sheets else "DEPENDS_ON",
                    target_name=f"Sheet {sheets[0]}" if sheets else doc_node,
                    target_type="DrawingSheet" if sheets else "Deliverable",
                    fact_text=f"Structural member {shape} specified in {doc_node}.",
                )
            )

        # 4. Physical Parameters with Units (supports temporal invalidation on revision!)
        for m in _PARAM_RE.finditer(text):
            raw_param = _normalize_param_name(m.group(1))
            if len(raw_param) < 2:
                continue
            val = m.group(2)
            unit = m.group(3)
            norm_key = re.sub(r"[^a-z0-9]+", "_", raw_param.lower()).strip("_")
            fact_key = f"param:{norm_key}"
            target_label = f"{val} {unit}"
            facts.append(
                ExtractedFact(
                    source_name=raw_param,
                    source_type="Parameter",
                    relation="SPECIFIES_PARAM",
                    target_name=target_label,
                    target_type="Parameter",
                    fact_text=f"[{source_ref}] {raw_param} = {val} {unit}",
                    fact_key=fact_key,
                    supersedes_previous=is_revision,
                    attributes={"value": val, "unit": unit, "source_ref": source_ref},
                )
            )

        return facts
