# PLE Graph Harness — Physical-Engineering's Last Exam (PLE)

An open-source (**MIT**) autonomous physical-engineering agent harness built for **[Google - Agent Harness on Physical-Engineering's Last Exam](https://www.kaggle.com/competitions/physical-engineerings-last-exam)** (85 expert-reviewed, long-horizon engineering tasks across **Structural**, **Civil**, **Electrical**, and **Mechanical** engineering: 29 public dev tasks / 56 hidden Stage 2 test tasks).

> **Companion Separated 3D Studio Web Platform (Vite + React + Three.js + Blender Kernel + Unity Physics):**  
> [`https://github.com/shreyanshcode-web/ple-3d-studio`](https://github.com/shreyanshcode-web/ple-3d-studio)

---

## Key Competition & Engineering Requirements Covered

| Requirement | Implementation in This Repository |
| --- | --- |
| **Target Stage 2 Model (`submission.yaml`)** | Configured for `google-cloud/gemini-4-hydrogen` with universal routing across all 11 `google-cloud/*` sponsored models |
| **Protocol v1 Execution Server (`serve.py`)** | WebSocket server on `0.0.0.0:$PORT` handling `task`, `exec`, `read_file`, `write_file`, `http`, `cancel`, `usage`, `done`, `error`, plus `/health` |
| **Standalone CLI Entrypoint (`harness.py`)** | Local autonomous evaluation driver supporting `native`, `claude-code`, `gemini-cli`, `codex`, and HTTP drivers |
| **Open-Source License (`LICENSE`)** | MIT License at repository root |
| **Artifacts Slot (`artifacts/`)** | Ready directory for unpacked `uv run python eval/run.py` dev-set deliverables (`<= 512 MiB`, `<= 10,000` files, zero LFS/symlinks) |
| **Container Readiness (`docker/`, `submission.yaml`)** | Offline-capable `debian:bookworm` / Python 3.12 container support (`2 CPUs, 4 GB RAM`, read-only `/opt/harness`, zero `.env` dependency) |
| **Stage 1 Writeup Kit (`docs/writeup_template.md`, `scripts/benchmark_eval.py`)** | `< 2,000`-word structured Kaggle Writeup draft + Matplotlib figure plotter (`fig2_score_vs_cost.png`, `fig3_failure_breakdown.png`) |

---

## Core Architecture

1. **Bitemporal Graph Memory (`ple_harness/memory/`)**
   - Adapted from Zep/GraphRAG patterns (`OntologyGenerator`, `GraphMemoryUpdater`, `InsightForge`, `PanoramaSearch`, `QuickSearch`) into a 100% self-contained local graph engine (`NetworkX` + `scikit-learn` TF-IDF/BM25).
   - Tracks `valid_at` / `invalid_at` / `expired_at` across drawing revisions and specification addenda so agents never cite superseded engineering parameters.

2. **Two-Tier Encrypted Fast Cache (`ple_harness/cache/`)**
   - **L1 (Redis)** encrypted hot cache + Pub/Sub telemetry with transparent thread-safe TTL-LRU in-memory fallback when no Redis daemon is running.
   - **L2 (SQLite WAL)** durable persistence for cache spillover, graph entities/edges, episodes, and audit logs.

3. **Cryptographic Security & Tamper-Evident Audit (`ple_harness/security/`)**
   - **AES-256-GCM** & **ChaCha20-Poly1305** AEAD envelope encryption (`CryptoEnvelope`) with **HKDF-SHA512** domain-separated subkeys (`cache`, `sqlite`, `audit`, `ipc`), Scrypt derivation, key rotation (`kid`), and Associated Authenticated Data (AAD).
   - **Tamper-Evident Audit Ledger** (`TamperEvidentAuditLedger`): SHA-256 hash-chained + HMAC-SHA256 signed records with binary Merkle root verification (`verify_chain()`).
   - **Zero-Trust Sandbox** (`SecurityGuard`): path confinement, dangerous shell pattern screening, secret redaction, and constant-time comparisons.

4. **Universal AI Model & Agent Interoperability (`ple_harness/models/`, `ple_harness/adapters/`)**
   - Supports all **11 Google-sponsored models** (`gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-4-argon`, `gemini-3.8-flash`, `gemini-3.1-pro-preview`, `gemma-4-26b`, `claude-opus-5-5`, `gpt-oss-120b`, `glm-5.2`, `llama-4-maverick`), plus `openai/*`, `anthropic/*`, `gemini/*`, `ollama/*`, `openai-compatible/*`, and `mock/*`.
   - Built-in **MCP JSON-RPC 2.0 server** (`PLEMemoryMCPServer` & `scripts/mcp_stdio_server.py`) and external driver adapters (`claude-code`, `gemini-cli`, `codex`, webhook).

5. **Domain Engineering Solvers, Sculta CAD & Unity-Architecture Physics (`ple_harness/engineering/`)**
   - **Parsers & Solvers**: PDF/DXF/IFC4 inspection, dimensional unit conversion checks, geotechnical clay footing settlement (`ACI 318-19`), cooling-tower 25-year LCC, and 3D AABB MEP-structural clash detection & rerouting.
   - **Sculta `0.4.6` Headless Engine (`tools/sculta/`)**: Strict manifold verification, `.glb`, `.step`, `.svg`, and quad `.png` orthographic blueprint rendering + AI `ScultaBuilderAgent`.
   - **Fixed-Timestep Rigid-Body & Environmental Physics (`physics_sim.py`)**: `60 Hz` `FixedUpdate` (`4` substeps) semi-implicit Euler + sequential impulse contact solver + Coulomb friction across Earth, ASCE 7 Seismic Shake Table, Flood Buoyancy, HVAC Wind Tunnel, Moon, and Zero-G conditions.

---

## Repository Structure

```text
ple-graph-harness/
├── submission.yaml              # Target google-cloud/gemini-4-hydrogen + install/serve entrypoints
├── serve.py                     # PLE Protocol v1 WebSocket server + optional telemetry/MCP HTTP API
├── harness.py                   # Standalone local CLI runner
├── requirements.txt / pyproject.toml
├── LICENSE                      # MIT License
├── artifacts/.gitkeep           # Target directory for unpacked uv run python eval/run.py outputs
├── ple_harness/                 # Core Python ML/Graph/Cache/Security/Engineering/Adapter package
├── tools/sculta/                # Lean Sculta 0.4.6 headless WASM CLI package manifest
├── scripts/                     # smoke_test.py, mcp_stdio_server.py, benchmark_eval.py
├── docs/writeup_template.md     # <2,000-word Kaggle Stage 1 Writeup structure
├── docker/Dockerfile.harness    # Container image definition for harness + Sculta
├── docker-compose.yml           # Redis L1 + Harness + ../ple-3d-studio UI stack
└── tests/                       # 18 automated unit & E2E integration tests
```

---

## Quick Start & Verification

### 1. Local Python Verification Suite
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
uv run python -m pytest -v
uv run python scripts/smoke_test.py
```

### 2. Full Docker Stack (Redis + Harness + Companion 3D Studio)
Clone [`ple-3d-studio`](https://github.com/shreyanshcode-web/ple-3d-studio) beside this repo (`../ple-3d-studio`), then run:
```bash
docker compose up --build
```
Open `http://localhost:3000` (Landing Page) or `http://localhost:3000/#/studio` (3D Blender/Unity Simulation Plane).

### 3. Official Kaggle PLE Submission Workflow
Inside a local clone of [`google-research/ple`](https://github.com/google-research/ple):
```bash
# 1. Validate harness structure & smoke protocol
uv run python -m kit check ../ple-graph-harness

# 2. Generate unpacked dev-set artifacts into artifacts/ (29 public dev tasks)
uv run python eval/run.py ../ple-graph-harness

# 3. Verify unpacked artifacts/ limits (<= 512 MiB, <= 10,000 files, no symlinks/LFS)
uv run python -m kit artifacts ../ple-graph-harness

# 4. Plot Writeup Score-vs-Cost & Failure Breakdown figures
uv run python scripts/benchmark_eval.py --input <eval_summary.json> --out-dir docs/figures

# 5. Commit unpacked artifacts/ and push HEAD SHA for Kaggle Writeup Project Links
git add -A && git commit -m "Add unpacked dev-set eval artifacts" && git push
git rev-parse HEAD
```

---

## Citation

If you use the PLE benchmark in your work, cite:
```bibtex
@misc{han2026ple,
  title  = {{PLE}: Physical-Engineering's Last Exam},
  author = {Rujun Han and Yufan Zhuang and Arijit Ray and Han Yu and Zhongying CuiZhu and George Lee and Yifei Ming and Binz Roy and Varun Sakalkar and Vishy Tirumalashetty and Burak Gokturk and Tomas Pfister and Chen-Yu Lee},
  year   = {2026},
  eprint = {2610.30537},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url    = {https://arxiv.org/abs/2610.30537}
}
```
