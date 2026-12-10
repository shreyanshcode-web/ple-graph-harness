# PLE Graph Harness — Kaggle Stage 1 Writeup Template (< 2,000 Words)

> **GitHub Repository:** `https://github.com/shreyanshcode-web/ple-graph-harness`
> **Commit SHA (`git rev-parse HEAD`):** `<RUN git rev-parse HEAD ON FINAL COMMIT WITH artifacts/>`
> **Target Stage 2 Model (`submission.yaml`):** `google-cloud/gemini-4-hydrogen`
> **Local Judge / Eval Setup:** `<STATE_JUDGE_MODEL_USED_FOR_DEV_RUNS>`

---

## Headline Finding

Replacing stateless flat-context prompting with an **encrypted bitemporal Graph Memory (`LocalTemporalGraph` + `InsightForge` + `PanoramaSearch`)**, **Redis L1 / SQLite WAL L2 deterministic memoization**, and a **pre-submission 3D BIM/unit verification gate** eliminates stale-revision errors, prevents 3D structural-MEP clashes, and establishes a reproducible performance-cost frontier across Gemini, Claude, and Open-Weight models.

---

## 1. Architecture Overview (Figure 1)

*Include Figure 1 (`architecture_diagram.png`) showing:*
1. **PLE Protocol v1 WebSocket Server (`serve.py`)** -> `TaskBridge` (`exec`, `read_file`, `write_file`, `http`)
2. **Encrypted L1/L2 Cache (`Redis` + `SQLite WAL` + `AES-256-GCM` / `HKDF-SHA512`)**
3. **Bitemporal Graph Memory (`InsightForge`, `PanoramaSearch`, `QuickSearch`, `GraphMemoryUpdater`)**
4. **Universal Model & Agent Adapter (`google-cloud/*`, `MCP JSON-RPC 2.0`, `External Agent Drivers`)**
5. **Engineering Solvers & Self-Audit Gate (`3D AABB Clash Detector`, `Unit Verifier`, `Footings/NPV`)**

---

## 2. Insight & Failure Analysis (25 pts)

Document observed failure modes on the 29 public dev tasks from `uv run python eval/run.py`:
- **Stale Revision / Addendum Usage:** Agents reading Drawing Sheet Rev A before noticing Addendum 2; mitigated via bitemporal edge invalidation (`PanoramaSearch`).
- **Silent Unit Conversion Drops:** Mixing `psf`/`kPa`, `GPM`/`L/s`, or `in`/`mm`; caught by `convert_unit()` dimensional enforcement.
- **3D Clearance & Structural Clash Oversights:** Routing chilled-water piping or supply ducts through wide-flange girders; caught by `detect_3d_clashes()`.
- **Controlled Ablations:** Report exact baseline vs +Graph Memory vs +Verification Gate dev scores (and what failed during iteration).

*Include Figure 3 (`fig3_failure_breakdown.png`).*

---

## 3. Engineering Reasoning Walkthrough (25 pts)

Walk step-by-step through one concrete dev task comparing a licensed PE's workflow against our agent's trajectory:
1. File reconnaissance & ontology extraction (`DrawingSheet`, `CodeClause`, `Parameter`, `MEPElement`)
2. Multi-subquery retrieval (`InsightForge`) + revision delta check (`PanoramaSearch`)
3. Quantitative Python solver execution (`exec` + `solvers.py`)
4. Self-audit loop (`EngineeringVerifier`) catching missing deliverables or residual clashes prior to `done`.

---

## 4. Cross-Model Generalizability (15 pts)

| Model (`model_api`) | Family | 29-Dev Mean Score | Avg Cost / Task | Avg Tokens | Notes |
| --- | --- | --- | --- | --- | --- |
| `google-cloud/gemini-4-hydrogen` | Gemini | `<RUN_EVAL>` | `<RUN_EVAL>` | `<RUN_EVAL>` | Target Stage 2 config |
| `google-cloud/claude-opus-5-5` | Claude | `<RUN_EVAL>` | `<RUN_EVAL>` | `<RUN_EVAL>` | Cross-family comparison |
| `google-cloud/gemma-4-26b` / Local | Open-Weight | `<RUN_EVAL>` | `<RUN_EVAL>` | `<RUN_EVAL>` | Local open-weight baseline |

---

## 5. Efficiency & Scaling (20 pts)

Analyze Redis L1 / SQLite L2 cache hit rates, zero-token deterministic fact extraction savings, and step/compute scaling across the 29 dev tasks.

*Include Figure 2 (`fig2_score_vs_cost.png`).*
