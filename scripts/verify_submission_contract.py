"""Official PLE Competition Kit / Stage 1 & Stage 2 Submission Contract Verifier."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

from ple_harness.config import SPONSORED_MODEL_FAMILIES

REPO_ROOT = Path(__file__).resolve().parent.parent

KEY_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"sk-ant-[A-Za-z0-9\-_]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
]


def verify_repository(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []

    # 1. Required root competition files
    for fname in ("submission.yaml", "serve.py", "harness.py", "LICENSE", "requirements.txt"):
        p = repo_root / fname
        if not p.exists():
            errors.append(f"Missing required root file: {fname}")

    # 2. submission.yaml contract (<= 16 KiB, valid name, official google-cloud/* model_api)
    sub_path = repo_root / "submission.yaml"
    sub_data: Dict[str, Any] = {}
    if sub_path.exists():
        raw_sub = sub_path.read_bytes()
        if len(raw_sub) > 16384:
            errors.append("submission.yaml exceeds 16 KiB limit.")
        sub_data = yaml.safe_load(raw_sub.decode("utf-8")) or {}
        name = str(sub_data.get("name") or "")
        if not re.match(r"^[a-z0-9][a-z0-9\-]{0,37}[a-z0-9]$", name):
            errors.append(f"Invalid submission.yaml name: {name!r}")
        model_api = str(sub_data.get("model_api") or "")
        if model_api not in SPONSORED_MODEL_FAMILIES:
            errors.append(f"submission.yaml model_api {model_api!r} is not in SPONSORED_MODEL_FAMILIES.")
        if not sub_data.get("install") or not sub_data.get("serve"):
            errors.append("submission.yaml must define install and serve commands.")

    # 3. License check (MIT or Apache-2.0)
    lic_path = repo_root / "LICENSE"
    if lic_path.exists():
        lic_txt = lic_path.read_text(encoding="utf-8", errors="replace")
        if "MIT License" not in lic_txt and "Apache License" not in lic_txt:
            errors.append("LICENSE must be MIT or Apache-2.0.")

    # 4. Line endings on core runtime scripts (avoid CRLF container failures if checked out on POSIX)
    for lf_file in ("submission.yaml", "serve.py", "harness.py", "requirements.txt"):
        p = repo_root / lf_file
        if p.exists() and b"\r\n" in p.read_bytes():
            warnings.append(f"{lf_file} has CRLF on Windows working tree (ensure .gitattributes keeps eol=lf on Linux).")

    # 5. Secret / leaked API key scan across tracked source
    for p in repo_root.rglob("*"):
        if not p.is_file():
            continue
        if any(part in (".venv", ".git", "node_modules", "__pycache__", ".pytest_cache") for part in p.parts):
            continue
        if p.suffix.lower() not in (".py", ".js", ".jsx", ".yaml", ".yml", ".json", ".md", ".txt", ".sh", ".ipynb"):
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for pat in KEY_PATTERNS:
            if pat.search(txt):
                errors.append(f"Potential API key literal found in {p.relative_to(repo_root)}")

    # 6. artifacts/ size and symlink constraints (<= 512 MiB, <= 10,000 files, <= 95 MiB/file, no symlinks)
    art_dir = repo_root / "artifacts"
    total_art_bytes = 0
    art_files = 0
    if art_dir.exists():
        for p in art_dir.rglob("*"):
            if p.is_symlink():
                errors.append(f"Symlink forbidden inside artifacts/: {p}")
            if p.is_file():
                sz = p.stat().st_size
                total_art_bytes += sz
                art_files += 1
                if sz > 95 * 1024 * 1024:
                    errors.append(f"Artifact file exceeds 95 MiB: {p}")
        if total_art_bytes > 512 * 1024 * 1024:
            errors.append("artifacts/ exceeds 512 MiB limit.")
        if art_files > 10000:
            errors.append("artifacts/ exceeds 10,000 files limit.")

    return {
        "ok": len(errors) == 0,
        "submission_name": sub_data.get("name"),
        "model_api": sub_data.get("model_api"),
        "sponsored_models_count": len(SPONSORED_MODEL_FAMILIES),
        "artifacts_files": art_files,
        "artifacts_bytes": total_art_bytes,
        "errors": errors,
        "warnings": warnings,
    }


def main() -> None:
    report = verify_repository()
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
