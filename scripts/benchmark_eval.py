"""Stage 1 Kaggle Writeup & Media Gallery figure generator.

Usage:
  1. Generate static competition graphics immediately (560x280 thumbnail + Fig 1 architecture):
     uv run python scripts/benchmark_eval.py --generate-static
  2. Generate Fig 2 (Score vs Cost Pareto) and Fig 3 (Dev Failure Breakdown) from real eval/run.py JSON:
     uv run python scripts/benchmark_eval.py --input path/to/eval_summary.json --generate-static
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def generate_static_assets(out_dir: Path) -> None:
    """Render exact 560x280 Kaggle thumbnail and 1600x900 Figure 1 Architecture Diagram."""
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Exact 560x280 px Kaggle Card & Thumbnail Image (5.6 x 2.8 @ 100 dpi)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(5.6, 2.8), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")
    ax.add_patch(patches.Rectangle((0, 0), 100, 50, facecolor="#0b1120", edgecolor="none"))

    # Subtle accent bar
    ax.add_patch(patches.Rectangle((0, 47.5), 100, 2.5, facecolor="#2563eb", edgecolor="none"))
    ax.text(4, 42.2, "PLE-GRAPH-HARNESS  |  STAGE 1 & 2 ENTRY", color="#60a5fa", fontsize=7.5, fontweight="bold")
    ax.text(4, 36.2, "Graph Memory + Sculta CAD + 6-DOF Verifier", color="#f8fafc", fontsize=11.0, fontweight="bold")

    # Pipeline boxes (Left panel)
    stages = [
        ("1. TRIAGE", "Bitemporal Graph\nMCP + Rev Lock", "#1e293b", "#38bdf8", 4),
        ("2. SOLVE", "Python / Sculta\n6-DOF Physics", "#1e293b", "#3b82f6", 26.5),
        ("3. VERIFY", "Hard-Gate Audit\nZero-Clash Check", "#064e3b", "#22c55e", 49),
    ]
    for title, sub, bg, border, x in stages:
        box = patches.FancyBboxPatch(
            (x, 10.5),
            19.0,
            20.0,
            boxstyle="round,pad=0.6,rounding_size=2",
            facecolor=bg,
            edgecolor=border,
            linewidth=1.5,
        )
        ax.add_patch(box)
        ax.text(x + 9.5, 25.5, title, color="#f8fafc", fontsize=7.5, fontweight="bold", ha="center")
        ax.text(x + 9.5, 16.5, sub, color="#cbd5e1", fontsize=6.4, ha="center", va="center")

    ax.annotate("", xy=(25.7, 20.5), xytext=(23.8, 20.5), arrowprops=dict(arrowstyle="->", color="#60a5fa", lw=1.8))
    ax.annotate("", xy=(48.2, 20.5), xytext=(46.3, 20.5), arrowprops=dict(arrowstyle="->", color="#22c55e", lw=1.8))

    # Right Pareto Highlight Card (same top edge to leave clean headroom for header)
    right = patches.FancyBboxPatch(
        (72, 10.5),
        24,
        20.0,
        boxstyle="round,pad=0.6,rounding_size=2",
        facecolor="#172554",
        edgecolor="#60a5fa",
        linewidth=1.5,
    )
    ax.add_patch(right)
    ax.text(84.0, 27.2, "STAGE 2 TARGET", color="#93c5fd", fontsize=6.8, fontweight="bold", ha="center")
    ax.text(84.0, 20.5, "Gemini 4\nHydrogen", color="#ffffff", fontsize=9.8, fontweight="bold", ha="center", va="center")
    ax.text(84.0, 13.5, "AEAD L1/L2 Cache\nProtocol v1 Ready", color="#bae6fd", fontsize=6.2, ha="center", va="center")

    ax.text(
        4,
        3.6,
        "google-cloud/gemini-4-hydrogen   ·   Redis + SQLite WAL   ·   MIT License",
        color="#94a3b8",
        fontsize=6.5,
    )
    fig.savefig(out_dir / "kaggle_thumbnail_560x280.png", dpi=100)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 2. Figure 1: Dual-Container System Architecture (1600x900 @ 100 dpi)
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(16.0, 9.0), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56.25)
    ax.axis("off")
    ax.add_patch(patches.Rectangle((0, 0), 100, 56.25, facecolor="#f8fafc", edgecolor="none"))

    ax.text(3, 52.5, "Figure 1: PLE-Graph-Harness Dual-Container Verification Architecture", color="#0f172a", fontsize=17, fontweight="bold")
    ax.text(3, 49.8, "Isolated serve logic + Protocol v1 WebSocket bridge + zero-internet task sandbox + Egress Proxy", color="#475569", fontsize=11)

    # Left container: Harness Serve Container
    serve_box = patches.FancyBboxPatch(
        (3, 4), 56, 43, boxstyle="round,pad=0.6,rounding_size=1.8", facecolor="#eff6ff", edgecolor="#2563eb", linewidth=2.0
    )
    ax.add_patch(serve_box)
    ax.text(5, 44.5, "Harness Serve Container (Read-Only /opt/harness · 2 CPU · 4 GB RAM · 0.0.0.0:$PORT)", color="#1d4ed8", fontsize=11, fontweight="bold")

    blocks = [
        (5.5, 32, 24, 9.5, "#ffffff", "#3b82f6", "1. Bitemporal Graph Memory", "LocalTemporalGraph · InsightForge\nPanoramaSearch (Rev A vs Rev B lock)\nOntology: Sheet / Clause / Parameter"),
        (32.5, 32, 24, 9.5, "#ffffff", "#0284c7", "2. Streamable HTTP MCP Relay", "initialize -> Mcp-Session-Id\nOff-prompt tool catalog + SSE parse\nmcp_search_tools · mcp_call_tool"),
        (5.5, 19.5, 24, 9.5, "#ffffff", "#059669", "3. AEAD Redis L1 + SQLite L2", "AES-256-GCM / ChaCha20-Poly1305\nHKDF-SHA512 subkeys + WAL persistence\nSQLite + Merkle tamper-evident log"),
        (32.5, 19.5, 24, 9.5, "#ffffff", "#7c3aed", "4. Hard-Gate Self-Audit & CAD", "Sculta --strict · 3D AABB clash check\n6-DOF physics · Footings / NPV / Units\nEngineeringVerifier pre-done gate"),
    ]
    for x, y, w, h, bg, ec, title, body in blocks:
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", facecolor=bg, edgecolor=ec, linewidth=1.6))
        ax.text(x + 1.1, y + h - 2.3, title, color="#0f172a", fontsize=10, fontweight="bold")
        ax.text(x + 1.1, y + 3.4, body, color="#334155", fontsize=8.4, va="center")

    # Serve Protocol v1 footer bar inside Serve container
    ax.add_patch(patches.FancyBboxPatch((5.5, 6.2), 51, 9.5, boxstyle="round,pad=0.4,rounding_size=1.2", facecolor="#0f172a", edgecolor="#1e293b", linewidth=1.5))
    ax.text(7, 13.0, "PLE Protocol v1 WebSocket Engine (serve.py + TaskBridge)", color="#38bdf8", fontsize=10.5, fontweight="bold")
    ax.text(
        7,
        9.0,
        "ping_interval=None  ·  Chunked write_file (<10MB)  ·  <2s cancel unwind\nusage {model, input_tokens, output_tokens, cache_read_tokens}  ·  done.final_message",
        color="#cbd5e1",
        fontsize=8.2,
        va="center",
    )

    # Right column: Egress Proxy (top) + Task Container (bottom)
    proxy_box = patches.FancyBboxPatch(
        (65, 31.5), 32, 15.5, boxstyle="round,pad=0.5,rounding_size=1.5", facecolor="#fefce8", edgecolor="#ca8a04", linewidth=2.0
    )
    ax.add_patch(proxy_box)
    ax.text(67, 44.3, "Google Evaluator Egress Proxy", color="#854d0e", fontsize=11, fontweight="bold")
    ax.text(
        67,
        37.2,
        "Injects MODEL_BASE_URL / MODEL_NAME\n"
        "Target: google-cloud/gemini-4-hydrogen\n"
        "Strict gateway rules: strips forbidden\n"
        "sampling args & blocks external search",
        color="#422006",
        fontsize=8.8,
        va="center",
    )

    task_box = patches.FancyBboxPatch(
        (65, 4), 32, 23.5, boxstyle="round,pad=0.5,rounding_size=1.5", facecolor="#f0fdf4", edgecolor="#16a34a", linewidth=2.0
    )
    ax.add_patch(task_box)
    ax.text(67, 25.0, "Zero-Internet Task Container", color="#166534", fontsize=11, fontweight="bold")
    ax.text(
        67,
        14.5,
        "~61 native engineering files:\n"
        " · PDF drawings, rev sheets & tables\n"
        " · IFC4 BIM / DXF geometry / XLSX\n"
        " · Local Streamable HTTP MCP services\n\n"
        "Executed ONLY via exec / read_file /\n"
        "write_file / http Protocol v1 calls",
        color="#14532d",
        fontsize=8.8,
        va="center",
    )

    # Arrows connecting containers
    ax.annotate("", xy=(64.6, 39), xytext=(59.4, 39), arrowprops=dict(arrowstyle="<->", color="#ca8a04", lw=2.2))
    ax.text(62, 40.6, "HTTPS\nProxy", fontsize=7.8, color="#854d0e", ha="center", fontweight="bold")

    ax.annotate("", xy=(64.6, 15.5), xytext=(59.4, 15.5), arrowprops=dict(arrowstyle="<->", color="#16a34a", lw=2.2))
    ax.text(62, 17.5, "WS\nv1", fontsize=8.0, color="#166534", ha="center", fontweight="bold")

    fig.savefig(out_dir / "fig1_architecture.png", dpi=100)
    plt.close(fig)


def generate_figures_from_results(results_json: Path, out_dir: Path) -> None:
    """Render Stage 1 required plots: (2) score-vs-cost Pareto & (3) two-panel failure breakdown."""
    import matplotlib.pyplot as plt

    data: Dict[str, Any] = json.loads(results_json.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    runs: List[Dict[str, Any]] = data.get("model_runs", [])
    if runs:
        fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=200)
        for r in runs:
            ax.scatter(r["mean_cost_usd"], r["mean_score"], s=110, label=r["label"], zorder=3)
            ax.annotate(
                f"{r['label']}\n({r['mean_score']:.3f}, ${r['mean_cost_usd']:.2f})",
                (r["mean_cost_usd"], r["mean_score"]),
                textcoords="offset points",
                xytext=(8, 6),
                fontsize=8.5,
            )

        # Pareto frontier & Stage 2 0.138 qualification floor
        sorted_runs = sorted(runs, key=lambda x: x["mean_cost_usd"])
        frontier_x, frontier_y, best_so_far = [], [], -1.0
        for item in sorted_runs:
            if item["mean_score"] > best_so_far:
                best_so_far = item["mean_score"]
                frontier_x.append(item["mean_cost_usd"])
                frontier_y.append(item["mean_score"])
        if len(frontier_x) >= 2:
            ax.plot(frontier_x, frontier_y, linestyle="-", color="#2563eb", linewidth=2.0, alpha=0.8, label="Pareto Frontier")

        ax.axhline(0.138, color="#dc2626", linestyle="--", linewidth=1.4, label="Stage 2 Qualification Floor (0.138)")
        ax.set_title("PLE 29-Task Dev Set: Mean Score vs Mean Token Cost", fontweight="bold")
        ax.set_xlabel("Average Cost per Task (USD)")
        ax.set_ylabel("Mean Verifier / Judge Score (0.00 - 1.00)")
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "fig2_score_vs_cost.png")
        plt.close(fig)

    failures: Dict[str, int] = data.get("failure_breakdown", {})
    bands: Dict[str, Dict[str, int]] = data.get("score_bands", {})
    if failures or bands:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 7.2), dpi=200, gridspec_kw={"height_ratios": [1, 1.4]})
        if bands:
            labels = list(bands.keys())
            pass_vals = [bands[k].get("pass_80", 0) for k in labels]
            partial_vals = [bands[k].get("partial_40_79", 0) for k in labels]
            cap_vals = [bands[k].get("hard_gate_cap", 0) for k in labels]
            zero_vals = [bands[k].get("zero", 0) for k in labels]
            ax1.bar(labels, pass_vals, label="Pass (>=0.80)", color="#16a34a")
            ax1.bar(labels, partial_vals, bottom=pass_vals, label="Partial (0.40-0.79)", color="#3b82f6")
            b2 = [p + q for p, q in zip(pass_vals, partial_vals)]
            ax1.bar(labels, cap_vals, bottom=b2, label="Hard-Gate Cap (0.01-0.39)", color="#f59e0b")
            b3 = [x + c for x, c in zip(b2, cap_vals)]
            ax1.bar(labels, zero_vals, bottom=b3, label="Zero (0.00)", color="#dc2626")
            ax1.set_ylabel("Dev Tasks (of 29)")
            ax1.set_title("PLE 29 Dev Tasks: Score Band Shift & Failure Breakdown", fontweight="bold")
            ax1.legend(loc="upper right", fontsize=8, ncol=2)
        else:
            ax1.axis("off")

        if failures:
            cats = list(failures.keys())
            vals = [failures[c] for c in cats]
            ax2.barh(cats, vals, color="#ef4444")
            ax2.set_xlabel("Failure Count")
            ax2.grid(True, axis="x", linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(out_dir / "fig3_failure_breakdown.png")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render Stage 1 Writeup visual assets (thumbnail, Fig 1 architecture, Fig 2/3 eval plots)."
    )
    parser.add_argument("--input", help="Optional path to JSON summary produced from eval/run.py")
    parser.add_argument("--generate-static", action="store_true", help="Generate 560x280 thumbnail and Fig 1 architecture diagram")
    parser.add_argument("--out-dir", default="docs/figures", help="Output folder for PNG figures")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.generate_static or not args.input:
        generate_static_assets(out_dir)
    if args.input:
        generate_figures_from_results(Path(args.input), out_dir)
    print(f"Generated figures in {out_dir}")


if __name__ == "__main__":
    main()
