"""Sandboxed Sculta 3D CAD Engine integration for PLE autonomous agents and 3D Studio."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..cache.hybrid_cache import HybridEncryptedCache
from ..security.audit import TamperEvidentAuditLedger
from ..security.crypto import sha256_digest
from ..security.sandbox import SecurityGuard
from .solvers import detect_3d_clashes


_PART_LINE_RE = re.compile(
    r"^- (?P<name>[A-Za-z0-9_\-]+): V=(?P<verts>\d+) F=(?P<faces>\d+) "
    r"WT=(?P<wt>\S+) NM=(?P<nm>\d+) B=(?P<b>\d+) g=(?P<genus>-?\d+) "
    r"vol=(?P<vol>-?\d+(?:\.\d+)?) "
    r"bbox=\[(?P<bmin>[^\]]+)\]\.\.\[(?P<bmax>[^\]]+)\] "
    r"size=\[(?P<size>[^\]]+)\]"
)


def parse_sculta_diagnostics(stdout: str) -> Dict[str, Any]:
    """Parse Sculta CLI `--strict --critique` diagnostics into structured invariants."""
    parts: List[Dict[str, Any]] = []
    critique_lines: List[str] = []
    queries: List[str] = []
    ok_line = ""

    for raw_line in (stdout or "").splitlines():
        line = raw_line.strip()
        if line.startswith("OK "):
            ok_line = line
        m = _PART_LINE_RE.match(line)
        if m:
            bmin = [float(x.strip()) for x in m.group("bmin").split(",")]
            bmax = [float(x.strip()) for x in m.group("bmax").split(",")]
            size = [float(x.strip()) for x in m.group("size").split(",")]
            # Sculta uses Z-up; convert bbox [x, y, z] -> Three.js Y-up [x, z, -y]
            three_min = [round(bmin[0], 4), round(bmin[2], 4), round(-bmax[1], 4)]
            three_max = [round(bmax[0], 4), round(bmax[2], 4), round(-bmin[1], 4)]
            parts.append(
                {
                    "name": m.group("name"),
                    "vertices": int(m.group("verts")),
                    "faces": int(m.group("faces")),
                    "watertight": m.group("wt") == "ok",
                    "non_manifold": int(m.group("nm")),
                    "boundary_holes": int(m.group("b")),
                    "genus": int(m.group("genus")),
                    "volume": float(m.group("vol")),
                    "bbox_zup_min": bmin,
                    "bbox_zup_max": bmax,
                    "bbox_yup_min": three_min,
                    "bbox_yup_max": three_max,
                    "size": size,
                }
            )
        elif line.startswith(("warn:", "critique:", "contact:", "lint:")):
            critique_lines.append(line)
        elif line.startswith("query:"):
            queries.append(line)

    all_watertight = bool(parts) and all(
        p["watertight"] and p["non_manifold"] == 0 and p["boundary_holes"] == 0 for p in parts
    )
    return {
        "status_line": ok_line,
        "part_count": len(parts),
        "all_watertight": all_watertight,
        "parts": parts,
        "critique": critique_lines,
        "queries": queries,
    }


SCULTA_DISCIPLINE_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "structural": {
        "title": "(A) Structural Engineering - Steel Frame & Roof Deck",
        "code": """# (A) Structural Engineering - Steel Frame & Critical Snow-Drift Roof Deck
col_h = 4.2
_col = box(0.28, 0.28, col_h, z0=0)
columns = _col | add(_col, at=[(4,0,0),(8,0,0),(12,0,0),(0,3.5,0),(4,3.5,0),(8,3.5,0),(12,3.5,0),(0,7,0),(4,7,0),(8,7,0),(12,7,0)]) | mat("structural_steel", color=(0.35, 0.42, 0.52), metallic=0.8, roughness=0.35)

girder_1 = box(12.3, 0.22, 0.38, at=(6.0, 0.0, 3.9)) | mat("girder", color=(0.3, 0.36, 0.45), metallic=0.8, roughness=0.35)
girder_2 = box(12.3, 0.22, 0.38, at=(6.0, 3.5, 3.9)) | mat("girder", color=(0.3, 0.36, 0.45), metallic=0.8, roughness=0.35)
girder_3 = box(12.3, 0.22, 0.38, at=(6.0, 7.0, 3.9)) | mat("girder", color=(0.3, 0.36, 0.45), metallic=0.8, roughness=0.35)

deck_std = box(7.8, 6.8, 0.10, at=(4.0, 3.5, 4.18)) | mat("deck_galv", color=(0.68, 0.74, 0.80), metallic=0.6, roughness=0.4)
deck_drift_zone = box(3.9, 6.8, 0.12, at=(10.0, 3.5, 4.19)) | mat("critical_drift", color=(0.88, 0.16, 0.16), metallic=0.2, roughness=0.4)
clearance(girder_2, deck_drift_zone)
""",
    },
    "civil": {
        "title": "(B) Civil Engineering - Campus Site, Wetland Buffer & Utility Corridor",
        "code": """# (B) Civil Engineering - Graded Pad, Campus Buildings & Utility Route
site_pad = box(14.0, 10.0, 0.30, at=(5.5, 3.0, 0.15)) | mat("soil_pad", color=(0.24, 0.29, 0.38), roughness=0.85)
wetland_buffer = box(4.0, 3.6, 0.12, at=(2.2, 3.0, 0.36)) | mat("wetland", color=(0.08, 0.62, 0.56), alpha=0.72, roughness=0.5)
lab_bldg = box(3.6, 2.4, 2.2, at=(8.4, 1.5, 1.4)) | mat("concrete", color=(0.62, 0.66, 0.72), roughness=0.6)
plant_bldg = box(4.0, 2.6, 1.8, at=(8.6, 5.2, 1.2)) | mat("concrete", color=(0.56, 0.60, 0.68), roughness=0.6)
utility_corridor = tube([(-0.8, 4.5, 0.42), (4.8, 5.6, 0.42), (6.4, 5.2, 0.42), (6.4, 1.5, 0.42)], r=0.12) | mat("utility_red", color=(0.90, 0.18, 0.18), roughness=0.35)
clearance(wetland_buffer, utility_corridor)
""",
    },
    "electrical": {
        "title": "(C) Electrical Engineering - 480V Switchboard & 32-Feeder Lineup",
        "code": """# (C) Electrical Engineering - Switchgear Room, 4-Bay MSB & Feeder Conduit
room_slab = box(12.5, 7.8, 0.20, at=(5.5, 3.0, 0.10)) | mat("slab", color=(0.26, 0.31, 0.38), roughness=0.8)
back_wall = box(12.5, 0.22, 3.6, at=(5.5, -0.8, 1.9)) | mat("masonry", color=(0.45, 0.50, 0.58), roughness=0.75)
msb_bay_1 = box(1.1, 1.0, 2.3, at=(1.8, 0.4, 1.35)) | mat("msb_red", color=(0.86, 0.16, 0.16), metallic=0.4, roughness=0.35)
msb_bay_2 = box(1.1, 1.0, 2.3, at=(3.0, 0.4, 1.35)) | mat("msb_red", color=(0.86, 0.16, 0.16), metallic=0.4, roughness=0.35)
msb_bay_3 = box(1.1, 1.0, 2.3, at=(4.2, 0.4, 1.35)) | mat("msb_red", color=(0.86, 0.16, 0.16), metallic=0.4, roughness=0.35)
xfmr_1500kva = box(1.8, 1.4, 1.9, at=(8.5, 0.6, 1.15)) | mat("transformer", color=(0.42, 0.48, 0.56), metallic=0.75, roughness=0.3)
feeder_bus = tube([(1.8, 0.4, 2.75), (4.2, 0.4, 2.75), (8.5, 0.6, 2.75), (8.5, 0.6, 2.15)], r=0.09) | mat("feeder_copper", color=(0.92, 0.25, 0.15), metallic=0.7, roughness=0.28)
clearance(msb_bay_3, xfmr_1500kva)
""",
    },
    "mechanical": {
        "title": "(D) Mechanical Engineering - 4-Cell Cooling Loop & Structural Clash Test",
        "code": """# (D) Mechanical Engineering - Girder Soffit vs Duct & Chilled-Water Piping
infill_beam = box(0.24, 6.0, 0.50, at=(6.0, 3.0, 3.70)) | mat("steel_beam", color=(0.36, 0.43, 0.52), metallic=0.8, roughness=0.35)
supply_duct = box(11.0, 0.65, 0.35, at=(6.0, 2.82, 3.17)) | mat("hvac_duct", color=(0.20, 0.72, 0.94), metallic=0.65, roughness=0.3)
chw_supply = pipe(0.085, 0.065, 11.2) | rot(0, 90, 0) | move(6.0, 1.73, 3.03) | mat("chw_green", color=(0.14, 0.78, 0.36), metallic=0.45, roughness=0.3)
cooling_cell_1 = box(1.4, 1.4, 2.2, at=(9.5, 4.8, 1.1)) | shell(0.08, open_top=true) | mat("tower_cell", color=(0.72, 0.76, 0.82), metallic=0.5, roughness=0.4)
cooling_cell_2 = box(1.4, 1.4, 2.2, at=(11.1, 4.8, 1.1)) | shell(0.08, open_top=true) | mat("tower_cell", color=(0.72, 0.76, 0.82), metallic=0.5, roughness=0.4)
clearance(infill_beam, supply_duct)
""",
    },
}


@dataclass
class ScultaRunResult:
    ok: bool
    diagnostics: Dict[str, Any]
    stdout: str
    stderr: str
    run_id: str
    artifacts: Dict[str, str] = field(default_factory=dict)
    clash_report: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "run_id": self.run_id,
            "diagnostics": self.diagnostics,
            "artifacts": self.artifacts,
            "clash_report": self.clash_report,
            "stdout": self.stdout,
            "stderr": self.stderr,
        }


class ScultaSandboxRunner:
    """Isolated sandbox runner for Sculta 0.4.6 CLI / WASM CAD compilation and testing."""

    def __init__(
        self,
        *,
        sandbox_root: Path,
        cache: Optional[HybridEncryptedCache] = None,
        audit: Optional[TamperEvidentAuditLedger] = None,
    ) -> None:
        self.sandbox_root = Path(sandbox_root).resolve()
        self.sandbox_root.mkdir(parents=True, exist_ok=True)
        self.guard = SecurityGuard([self.sandbox_root], strict=True)
        self.cache = cache
        self.audit = audit
        self._cmd_prefix = self._discover_sculta_cmd()

    @staticmethod
    def _discover_sculta_cmd() -> Optional[List[str]]:
        native = shutil.which("sculta")
        if native:
            return [native]

        repo_root = Path(__file__).resolve().parent.parent.parent
        node_bin = shutil.which("node")
        if node_bin:
            for candidate in (
                repo_root / "tools" / "sculta" / "node_modules" / "sculta-3d" / "bin" / "sculta.mjs",
                repo_root / "frontend" / "node_modules" / "sculta-3d" / "bin" / "sculta.mjs",
            ):
                if candidate.exists():
                    return [node_bin, str(candidate)]

        npx_bin = shutil.which("npx") or shutil.which("npx.cmd")
        if npx_bin:
            return [npx_bin, "-y", "sculta-3d"]
        return None

    @property
    def is_available(self) -> bool:
        return self._cmd_prefix is not None

    def version(self) -> str:
        if not self._cmd_prefix:
            return "unavailable"
        try:
            proc = subprocess.run(
                [*self._cmd_prefix, "--version"],
                text=True,
                capture_output=True,
                timeout=15,
            )
            return (proc.stdout or proc.stderr).strip()
        except Exception as exc:
            return f"error: {exc}"

    def eval_script(
        self,
        code: str,
        *,
        session_id: str = "sandbox",
        strict: bool = True,
        critique: bool = True,
        scene: bool = True,
        unit: str = "m",
        export_step: bool = True,
        export_svg: bool = True,
        export_png: bool = True,
    ) -> ScultaRunResult:
        """Compile, verify watertightness, lint, and export `.glb/.step/.svg/.png` in sandbox."""
        if not code.strip():
            raise ValueError("Sculta-Pipe script cannot be empty")
        if self._cmd_prefix is None:
            raise RuntimeError("Sculta CLI/WASM runtime not found (install Node.js + sculta-3d or native sculta)")

        run_id = sha256_digest(f"{session_id}|{unit}|{strict}|{code}")[:16]
        run_dir = self.guard.resolve_safe_path(run_id, base_dir=self.sandbox_root)
        run_dir.mkdir(parents=True, exist_ok=True)

        script_path = run_dir / "model.sculta"
        script_path.write_text(code, encoding="utf-8")

        glb_path = run_dir / "scene.glb"
        step_path = run_dir / "model.step"
        svg_path = run_dir / "blueprint.svg"
        png_path = run_dir / "preview.png"

        cmd: List[str] = [
            *self._cmd_prefix,
            "eval",
            "--unit",
            unit,
        ]
        if strict:
            cmd.append("--strict")
        if critique:
            cmd.append("--critique")
        if scene:
            cmd.append("--scene")
        cmd.extend(["--out", str(glb_path)])
        if export_svg:
            cmd.extend(["--draw", str(svg_path)])
        if export_png:
            cmd.extend(["--render", str(png_path), "--view", "iso"])
        cmd.append(str(script_path))

        proc = subprocess.run(
            cmd,
            cwd=str(run_dir),
            text=True,
            capture_output=True,
            timeout=45,
        )

        # Optionally generate analytic B-Rep STEP export if main eval succeeded
        if proc.returncode == 0 and export_step:
            step_cmd = [*self._cmd_prefix, "eval", "--unit", unit]
            if scene:
                step_cmd.append("--scene")
            step_cmd.extend(["--out", str(step_path), str(script_path)])
            subprocess.run(step_cmd, cwd=str(run_dir), text=True, capture_output=True, timeout=30)

        stdout = SecurityGuard.redact_secrets(proc.stdout or "")
        stderr = SecurityGuard.redact_secrets(proc.stderr or "")
        diag = parse_sculta_diagnostics(stdout)

        # Feed Sculta-verified bounding boxes into our 3D AABB Clash Detector
        def _infer_part_meta(part_name: str) -> tuple[str, str]:
            low = part_name.lower()
            if any(k in low for k in ("col", "girder", "beam", "deck", "slab", "joist")):
                return "structural", "beam" if ("girder" in low or "beam" in low) else "column"
            if any(k in low for k in ("site", "wetland", "bldg", "footing", "pad", "utility")):
                return "civil", "site"
            if any(k in low for k in ("msb", "xfmr", "feeder", "bus", "panel")):
                return "electrical", "panel"
            if any(k in low for k in ("duct", "chw", "pipe", "cooling", "tower", "chiller")):
                return "mechanical", "chw_pipe" if ("chw" in low or "pipe" in low) else "duct"
            return "sculta_part", part_name

        bbox_elements = []
        for p in diag["parts"]:
            disc, cat = _infer_part_meta(p["name"])
            bbox_elements.append(
                {
                    "id": p["name"],
                    "name": p["name"],
                    "discipline": disc,
                    "category": cat,
                    "min_xyz": p["bbox_yup_min"],
                    "max_xyz": p["bbox_yup_max"],
                }
            )
        clash_report = detect_3d_clashes(bbox_elements) if bbox_elements else {}

        artifacts: Dict[str, str] = {}
        for key, fpath in (("glb", glb_path), ("step", step_path), ("svg", svg_path), ("png", png_path)):
            if fpath.exists() and fpath.stat().st_size > 0:
                artifacts[key] = fpath.name

        ok = proc.returncode == 0 and (not strict or diag["all_watertight"] or diag["part_count"] == 0)

        if self.audit is not None:
            self.audit.record(
                session_id=session_id,
                event_type="sculta_eval",
                payload={
                    "run_id": run_id,
                    "ok": ok,
                    "parts": diag["part_count"],
                    "watertight": diag["all_watertight"],
                },
            )

        res = ScultaRunResult(
            ok=ok,
            diagnostics=diag,
            stdout=stdout,
            stderr=stderr,
            run_id=run_id,
            artifacts=artifacts,
            clash_report=clash_report,
        )
        if self.cache is not None and ok:
            self.cache.set("sculta_runs", run_id, res.to_dict())
        return res

    def resolve_artifact_path(self, run_id: str, filename: str) -> Path:
        if not re.fullmatch(r"[a-f0-9]{16}", run_id):
            raise ValueError("Invalid run_id")
        if filename not in ("scene.glb", "model.step", "blueprint.svg", "preview.png", "model.sculta"):
            raise ValueError(f"Artifact not permitted: {filename}")
        target = self.guard.resolve_safe_path(f"{run_id}/{filename}", base_dir=self.sandbox_root)
        if not target.exists():
            raise FileNotFoundError(f"Artifact missing: {filename}")
        return target
