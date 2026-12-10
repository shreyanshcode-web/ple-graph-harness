"""Offline ablation & Stage 1 Writeup figure generator (uses real kit eval outputs when provided)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def generate_figures_from_results(results_json: Path, out_dir: Path) -> None:
    """Render Stage 1 required plots: (2) score-vs-cost and (3) dev-set failure breakdown."""
    import matplotlib.pyplot as plt

    data: Dict[str, Any] = json.loads(results_json.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    runs: List[Dict[str, Any]] = data.get("model_runs", [])
    if runs:
        fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=160)
        for r in runs:
            ax.scatter(r["mean_cost_usd"], r["mean_score"], s=95, label=r["label"])
            ax.annotate(
                f"{r['label']}\n({r['mean_score']:.3f}, ${r['mean_cost_usd']:.2f})",
                (r["mean_cost_usd"], r["mean_score"]),
                textcoords="offset points",
                xytext=(8, 6),
                fontsize=8.5,
            )
        ax.set_title("PLE 29-Task Dev Set: Mean Score vs Mean Token Cost")
        ax.set_xlabel("Average Cost per Task (USD)")
        ax.set_ylabel("Mean Rubric / Verifier Score (0.0 - 1.0)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "fig2_score_vs_cost.png")
        plt.close(fig)

    failures: Dict[str, int] = data.get("failure_breakdown", {})
    if failures:
        fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=160)
        cats = list(failures.keys())
        vals = [failures[c] for c in cats]
        ax.barh(cats, vals)
        ax.set_title("PLE 29 Dev Tasks: Root-Cause Failure Breakdown")
        ax.set_xlabel("Failure Count")
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(out_dir / "fig3_failure_breakdown.png")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot Stage 1 Writeup figures from an official PLE eval summary JSON."
    )
    parser.add_argument("--input", required=True, help="Path to JSON summary produced from eval/run.py")
    parser.add_argument("--out-dir", default="docs/figures", help="Output folder for PNG figures")
    args = parser.parse_args()
    generate_figures_from_results(Path(args.input), Path(args.out_dir))
    print(f"Generated figures in {args.out_dir}")


if __name__ == "__main__":
    main()
