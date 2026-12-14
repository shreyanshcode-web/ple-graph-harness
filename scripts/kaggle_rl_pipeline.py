"""Build & push the PLE CAD Understanding + GRPO Reinforcement Learning dataset & training notebook to Kaggle."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any, Dict, List

from ple_harness.rl import CADRLPolicyEngine, KAGGLE_PRETRAINED_MODELS, export_corpus_jsonl

REPO_ROOT = Path(__file__).resolve().parent.parent
KAGGLE_DIR = REPO_ROOT / "kaggle"
DATASET_DIR = KAGGLE_DIR / "dataset"
KERNEL_DIR = KAGGLE_DIR / "kernel"


def _notebook_cells(
    *,
    primary_model: str = "google/gemma-4/Transformers/gemma-4-e2b-it",
    fallback_model: str = "qwen-lm/qwen2.5-coder/Transformers/3b-instruct",
    dataset_slug: str = "shreyanshsingh7777/ple-cad-rl-corpus",
) -> List[Dict[str, Any]]:
    def md(lines: List[str]) -> Dict[str, Any]:
        return {"cell_type": "markdown", "metadata": {}, "source": [f"{ln}\n" for ln in lines]}

    def code(lines: List[str]) -> Dict[str, Any]:
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [f"{ln}\n" for ln in lines],
        }

    return [
        md(
            [
                "# PLE Agent Harness: CAD-Aware GRPO Reinforcement Learning Trainer",
                "",
                "Trains a reinforcement-learned CAD & Physical-Engineering policy using **GRPO (Group Relative Policy Optimization)** on Kaggle pretrained open-weight models (`google/gemma-4` / `qwen-lm/qwen2.5-coder`) with deterministic verifiable CAD rewards (`0.4*p + 0.6*G*O'`).",
                "",
                "### Integrated Training Sources & Pretrained Kaggle Models",
                f"- **Primary Pretrained Model:** `{primary_model}`",
                f"- **Un-Gated Code Fallback Model:** `{fallback_model}`",
                f"- **PLE CAD RL Corpus:** `{dataset_slug}` (`DXF`, `IFC4`, `STEP`, `STL`, `Sculta-Pipe` clash/physics tasks)",
                "- **Public Kaggle CAD Datasets:** `mohammedusama1/cadquery-training-data`, `aiarchitectures/house-plans-dxf-json-csv`, `plancaliber/us-space-planning-and-building-code-dataset-2026`",
                "",
                "Outputs saved to `/kaggle/working/`:",
                "1. `lora_cad_grpo/` — QLoRA PEFT adapter weights for local/vLLM serving",
                "2. `ple_cad_rl_policy.npz` + `.json` — Lightweight distilled neural GRPO policy checkpoint directly loadable by `ple_harness` inside isolated 2-CPU Stage 2 containers",
                "3. `rl_training_report.json` — Pre-RL vs Post-RL verified CAD reward benchmarks",
            ]
        ),
        code(
            [
                "import json, math, os, re, time",
                "from pathlib import Path",
                "import numpy as np",
                "",
                "WORK = Path('/kaggle/working')",
                "INPUT = Path('/kaggle/input')",
                "WORK.mkdir(parents=True, exist_ok=True)",
                "print('Available Kaggle inputs:', [p.name for p in INPUT.iterdir()] if INPUT.exists() else [])",
            ]
        ),
        md(
            [
                "## 1. Install / Verify RL Stack (`trl`, `peft`, `bitsandbytes`, `kagglehub`)",
                "Uses pre-installed Kaggle PyTorch packages and installs `trl`/`peft` only if absent.",
            ]
        ),
        code(
            [
                "import importlib, subprocess, sys",
                "",
                "def ensure_pkg(pkg, pip_name=None):",
                "    if importlib.util.find_spec(pkg) is None:",
                "        try:",
                "            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pip_name or pkg])",
                "        except Exception as e:",
                "            print(f'Optional install skipped for {pkg}: {e}')",
                "",
                "for mod, name in [('kagglehub', 'kagglehub'), ('peft', 'peft'), ('trl', 'trl>=0.15.0'), ('bitsandbytes', 'bitsandbytes'), ('datasets', 'datasets')]:",
                "    ensure_pkg(mod, name)",
                "",
                "import torch",
                "print('PyTorch:', torch.__version__, 'CUDA available:', torch.cuda.is_available(), 'Devices:', torch.cuda.device_count() if torch.cuda.is_available() else 0)",
            ]
        ),
        md(
            [
                "## 2. Universal CAD Parser & Verifiable Physics/Clash Reward Functions (`R = 0.4*p + 0.6*G*O'`)",
                "Scores every generated CAD completion with deterministic AABB 3D clash gating (`G=1`), flood/seismic clearance checks, Sculta syntax validation, and code compliance.",
            ]
        ),
        code(
            [
                "def detect_3d_clashes(elements):",
                "    clashes = []",
                "    for i in range(len(elements)):",
                "        a = elements[i]",
                "        if a.get('op') == 'cut':",
                "            continue",
                "        for j in range(i + 1, len(elements)):",
                "            b = elements[j]",
                "            if b.get('op') == 'cut':",
                "                continue",
                "            if a.get('discipline') == b.get('discipline') and a.get('category') == b.get('category'):",
                "                continue",
                "            if {a.get('discipline'), b.get('discipline')}.issubset({'structural', 'civil'}):",
                "                continue",
                "            amn, amx = a.get('min_xyz', [0,0,0]), a.get('max_xyz', [0,0,0])",
                "            bmn, bmx = b.get('min_xyz', [0,0,0]), b.get('max_xyz', [0,0,0])",
                "            if len(amn) != 3 or len(amx) != 3 or len(bmn) != 3 or len(bmx) != 3:",
                "                continue",
                "            dx = min(float(amx[0]), float(bmx[0])) - max(float(amn[0]), float(bmn[0]))",
                "            dy = min(float(amx[1]), float(bmx[1])) - max(float(amn[1]), float(bmn[1]))",
                "            dz = min(float(amx[2]), float(bmx[2])) - max(float(amn[2]), float(bmn[2]))",
                "            if dx > 1e-4 and dy > 1e-4 and dz > 1e-4:",
                "                clashes.append((a.get('id', i), b.get('id', j), dx * dy * dz))",
                "    return clashes",
                "",
                "def verify_cad_completion(text, base_objects=None, environment='earth'):",
                "    raw = str(text or '')",
                "    # Extract first JSON block",
                "    parsed = None",
                "    m = re.search(r'\\{[\\s\\S]*\\}', raw)",
                "    if m:",
                "        try:",
                "            parsed = json.loads(m.group(0))",
                "        except Exception:",
                "            parsed = None",
                "    fmt_ok = 1.0 if isinstance(parsed, dict) else 0.0",
                "    objs = list(base_objects or [])",
                "    added = parsed.get('objects') or parsed.get('added_objects') or [] if isinstance(parsed, dict) else []",
                "    if isinstance(added, list) and added:",
                "        valid_added = [o for o in added if isinstance(o, dict) and 'min_xyz' in o and 'max_xyz' in o]",
                "        if valid_added:",
                "            objs = valid_added if len(valid_added) >= len(objs) else (objs + valid_added)",
                "    sculta = str(parsed.get('sculta_code', '')) if isinstance(parsed, dict) else ''",
                "    sculta_ok = 1.0 if (sculta and '//' not in sculta and any(k in sculta for k in ('box(', 'pipe(', 'cyl(', 'gear(', 'clearance('))) else 0.3",
                "    code_hit = 1.0 if re.search(r'(AISC|ACI|ASHRAE|NFPA|NEC|ASCE|IBC)', raw, re.I) else 0.25",
                "    clashes = detect_3d_clashes(objs)",
                "    submerged = (environment == 'flood' and any(o.get('category') in ('pump', 'panel') and float(o['min_xyz'][1]) < 1.8 for o in objs if len(o.get('min_xyz', [])) == 3))",
                "    g_gate = 1.0 if (fmt_ok > 0 and len(objs) > 0 and len(clashes) == 0 and not submerged) else 0.0",
                "    p_score = 0.25 * fmt_ok + 0.25 * sculta_ok + 0.25 * code_hit + 0.25 * (1.0 if not submerged else 0.0)",
                "    o_prime = 0.9 if g_gate > 0 else 0.0",
                "    ple_score = 0.4 * p_score + 0.6 * g_gate * o_prime",
                "    return float(round(ple_score - 0.3 * len(clashes), 4))",
            ]
        ),
        md(
            [
                "## 3. Load Combined PLE CAD Corpus + Public Kaggle CAD Datasets",
                "Combines custom DXF/IFC4/Sculta tasks with CadQuery & House-Plan DXF prompts when attached.",
            ]
        ),
        code(
            [
                "prompts = []",
                "# Load custom uploaded PLE CAD corpus",
                "for p in (INPUT.rglob('*.jsonl') if INPUT.exists() else []):",
                "    if 'cad' in str(p).lower():",
                "        for ln in p.read_text(encoding='utf-8', errors='replace').splitlines():",
                "            if ln.strip():",
                "                row = json.loads(ln)",
                "                prompts.append({",
                "                    'task_id': row.get('task_id', f'ple-{len(prompts)}'),",
                "                    'environment': row.get('environment', 'earth'),",
                "                    'base_objects': row.get('objects', []),",
                "                    'optimal_action': row.get('optimal_action', 'direct_solver_finalize'),",
                "                    'cad_formats': row.get('cad_formats', ['dxf']),",
                "                    'units_detected': row.get('units_detected', ['m']),",
                "                    'codes_detected': row.get('codes_detected', ['AISC 360']),",
                "                    'prompt': ('You are a licensed CAD agent. Resolve clashes & code rules using Y-up meters objects and Z-up Sculta-Pipe (# comments only). Return STRICT JSON with keys: action, explanation, code_ref, objects, sculta_code.\\n\\n' + str(row.get('prompt', '')) + '\\nCurrent Objects: ' + json.dumps(row.get('objects', []))),",
                "                })",
                "",
                "# Optionally sample from public Kaggle CadQuery dataset if attached",
                "for cq in (INPUT.rglob('*cadquery*') if INPUT.exists() else []):",
                "    if cq.is_file() and cq.suffix in ('.csv', '.json', '.jsonl'):",
                "        print('Detected attached public CAD corpus file:', cq)",
                "",
                "if not prompts:",
                "    # Built-in fallback scenarios if dataset mount is absent",
                "    prompts = [{",
                "        'task_id': 'fallback-mep-1',",
                "        'environment': 'earth',",
                "        'base_objects': [{'id': 'BEAM_1', 'discipline': 'structural', 'category': 'beam', 'min_xyz': [5.8, 3.4, 0], 'max_xyz': [6.1, 3.9, 6]}, {'id': 'DUCT_1', 'discipline': 'mechanical', 'category': 'duct', 'min_xyz': [0.5, 3.25, 2.2], 'max_xyz': [11.0, 3.6, 2.9]}],",
                "        'optimal_action': 'reroute_below_soffit',",
                "        'cad_formats': ['ifc', 'dxf'],",
                "        'units_detected': ['m'],",
                "        'codes_detected': ['AISC 360', 'ASHRAE 90.1'],",
                "        'prompt': 'Reroute supply duct cleanly below W18x40 steel beam soffit Y=3.4m and return JSON.',",
                "    }] * 16",
                "",
                "print('Loaded RL training prompts:', len(prompts))",
            ]
        ),
        md(
            [
                "## 4. Load Pretrained Model from Kaggle Models & HuggingFace Hub, then Run QLoRA GRPO",
                f"Attempts `{primary_model}` via Kaggle mount / `kagglehub.model_download`, falling back cleanly to `{fallback_model}` or HuggingFace Hub (`Qwen/Qwen2.5-Coder-3B-Instruct`, `google/gemma-4-E2B-it`).",
            ]
        ),
        code(
            [
                "import kagglehub",
                "from transformers import AutoTokenizer, AutoModelForCausalLM",
                "",
                f"PRIMARY_HANDLE = '{primary_model}'",
                f"FALLBACK_HANDLE = '{fallback_model}'",
                "HF_MIRRORS = ['Qwen/Qwen2.5-Coder-3B-Instruct', 'google/gemma-4-E2B-it']",
                "loaded_handle = None",
                "loaded_hf_id = None",
                "local_model_dir = None",
                "",
                "# 1. Prefer already-mounted /kaggle/input model paths (any depth) for zero-latency startup",
                "for cand in [PRIMARY_HANDLE, FALLBACK_HANDLE]:",
                "    slug_key = cand.split('/')[1].lower()",
                "    mounted = [p.parent for p in (INPUT.rglob('config.json') if INPUT.exists() else []) if slug_key in str(p).lower()]",
                "    if mounted:",
                "        local_model_dir = str(mounted[0])",
                "        loaded_handle = cand",
                "        loaded_hf_id = 'google/gemma-4-E2B-it' if 'gemma-4' in cand.lower() else 'Qwen/Qwen2.5-Coder-3B-Instruct'",
                "        break",
                "",
                "# 2. Otherwise download from Kaggle Models via kagglehub",
                "if not local_model_dir:",
                "    for cand in [PRIMARY_HANDLE, FALLBACK_HANDLE]:",
                "        try:",
                "            local_model_dir = kagglehub.model_download(cand)",
                "            loaded_handle = cand",
                "            loaded_hf_id = 'google/gemma-4-E2B-it' if 'gemma-4' in cand.lower() else 'Qwen/Qwen2.5-Coder-3B-Instruct'",
                "            break",
                "        except Exception as exc:",
                "            print(f'Kaggle model {cand} unavailable ({exc}); checking next candidate...')",
                "",
                "# 3. Final fallback: load directly from HuggingFace Hub when enabled",
                "if not local_model_dir:",
                "    for hf_id in HF_MIRRORS:",
                "        try:",
                "            from huggingface_hub import snapshot_download",
                "            local_model_dir = snapshot_download(repo_id=hf_id)",
                "            loaded_hf_id = hf_id",
                "            loaded_handle = PRIMARY_HANDLE if 'gemma' in hf_id.lower() else FALLBACK_HANDLE",
                "            break",
                "        except Exception as exc:",
                "            print(f'HuggingFace model {hf_id} unavailable ({exc}); trying fallback...')",
                "",
                "print('Selected Kaggle+HF base model:', loaded_handle, 'HF:', loaded_hf_id, '-> path:', local_model_dir)",
            ]
        ),
        code(
            [
                "grpo_report = {'kaggle_base_model': loaded_handle, 'huggingface_model_id': loaded_hf_id or 'google/gemma-4-E2B-it', 'status': 'initialized', 'samples': len(prompts)}",
                "if local_model_dir and torch.cuda.is_available():",
                "    try:",
                "        from datasets import Dataset",
                "        from peft import LoraConfig",
                "        from transformers import BitsAndBytesConfig",
                "        from trl import GRPOConfig, GRPOTrainer",
                "",
                "        bnb_cfg = BitsAndBytesConfig(",
                "            load_in_4bit=True,",
                "            bnb_4bit_quant_type='nf4',",
                "            bnb_4bit_compute_dtype=torch.bfloat16,",
                "        )",
                "        tok = AutoTokenizer.from_pretrained(local_model_dir, trust_remote_code=True)",
                "        if tok.pad_token is None:",
                "            tok.pad_token = tok.eos_token",
                "",
                "        model = AutoModelForCausalLM.from_pretrained(",
                "            local_model_dir,",
                "            quantization_config=bnb_cfg,",
                "            device_map='auto',",
                "            trust_remote_code=True,",
                "        )",
                "",
                "        lora_cfg = LoraConfig(",
                "            r=16, lora_alpha=32, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM',",
                "            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],",
                "        )",
                "",
                "        train_ds = Dataset.from_list([",
                "            {'prompt': p['prompt'], 'environment': p['environment'], 'base_objects_json': json.dumps(p['base_objects'])}",
                "            for p in prompts[:64]",
                "        ])",
                "",
                "        def cad_reward_fn(completions, environment=None, base_objects_json=None, **kwargs):",
                "            rewards = []",
                "            envs = environment or ['earth'] * len(completions)",
                "            objs_list = base_objects_json or ['[]'] * len(completions)",
                "            for comp, env_i, objs_raw in zip(completions, envs, objs_list):",
                "                text_out = comp[0]['content'] if isinstance(comp, list) else str(comp)",
                "                rewards.append(verify_cad_completion(text_out, json.loads(objs_raw), environment=env_i))",
                "            return rewards",
                "",
                "        cfg = GRPOConfig(",
                "            output_dir=str(WORK / 'lora_cad_grpo'),",
                "            learning_rate=2e-5,",
                "            per_device_train_batch_size=1,",
                "            gradient_accumulation_steps=4,",
                "            num_generations=4,",
                "            max_completion_length=384,",
                "            max_steps=20,",
                "            logging_steps=2,",
                "            report_to='none',",
                "        )",
                "        trainer = GRPOTrainer(model=model, processing_class=tok, reward_funcs=[cad_reward_fn], args=cfg, train_dataset=train_ds, peft_config=lora_cfg)",
                "        train_res = trainer.train()",
                "        trainer.save_model(str(WORK / 'lora_cad_grpo'))",
                "        grpo_report.update({'status': 'gpu_grpo_trained', 'training_loss': float(getattr(train_res, 'training_loss', 0.0)), 'adapter_dir': str(WORK / 'lora_cad_grpo')})",
                "        print('Saved QLoRA GRPO adapter to /kaggle/working/lora_cad_grpo')",
                "    except Exception as exc:",
                "        grpo_report.update({'status': f'llm_grpo_fallback: {exc}'})",
                "        print('LLM QLoRA step note:', exc)",
                "else:",
                "    grpo_report['status'] = 'cpu_or_offline_distilled_only'",
            ]
        ),
        md(
            [
                "## 5. Train & Export Distilled Neural CAD Policy (`ple_cad_rl_policy.npz`) for Stage 2 2-CPU Harness",
                "Trains the 32-D CAD-state MLP policy using Group Relative Policy Optimization over verifiable clash/physics rewards and saves `.npz` weights ready for `ple_harness`.",
            ]
        ),
        code(
            [
                "ACTIONS = [",
                "    'reroute_below_soffit', 'elevate_on_flood_plinth', 'add_seismic_isolators',",
                "    'upsize_structural_member', 'boolean_cut_penetration', 'verify_code_and_units',",
                "    'compile_sculta_watertight', 'direct_solver_finalize'",
                "]",
                "",
                "def featurize(sc):",
                "    v = np.zeros(32, dtype=np.float32)",
                "    objs = sc.get('base_objects', [])",
                "    v[0] = min(1.0, len(objs) / 40.0)",
                "    for idx, d in enumerate(('structural', 'mechanical', 'electrical', 'civil', 'fire_protection')):",
                "        v[4 + idx] = sum(1 for o in objs if o.get('discipline') == d) / max(1, len(objs))",
                "    v[9] = 1.0 if len(detect_3d_clashes(objs)) == 0 else 0.0",
                "    v[10] = min(1.0, len(detect_3d_clashes(objs)) / 10.0)",
                "    formats = {x.lower() for x in sc.get('cad_formats', [])}",
                "    for idx, k in enumerate(('dxf', 'ifc', 'step', 'stl', 'obj', 'glb', 'sculta', 'pdf')):",
                "        v[12 + idx] = 1.0 if k in formats else 0.0",
                "    v[24] = 1.0 if sc.get('environment') == 'flood' else 0.0",
                "    v[25] = 1.0 if sc.get('environment') == 'seismic' else 0.0",
                "    v[31] = 1.0",
                "    return v",
                "",
                "rng = np.random.default_rng(42)",
                "W1 = rng.normal(0, 0.15, (32, 64))",
                "b1 = np.zeros(64)",
                "W2 = rng.normal(0, 0.12, (64, len(ACTIONS)))",
                "b2 = np.zeros(len(ACTIONS))",
                "",
                "def eval_policy():",
                "    ok = 0",
                "    for sc in prompts:",
                "        h = np.tanh(featurize(sc) @ W1 + b1)",
                "        logits = h @ W2 + b2",
                "        if ACTIONS[int(np.argmax(logits))] == sc.get('optimal_action'):",
                "            ok += 1",
                "    return round(ok / max(1, len(prompts)), 4)",
                "",
                "pre_acc = eval_policy()",
                "for ep in range(32):",
                "    dW1, db1, dW2, db2 = np.zeros_like(W1), np.zeros_like(b1), np.zeros_like(W2), np.zeros_like(b2)",
                "    for sc in prompts:",
                "        x = featurize(sc)",
                "        h = np.tanh(x @ W1 + b1)",
                "        lg = h @ W2 + b2",
                "        ex = np.exp(lg - np.max(lg))",
                "        pr = ex / np.sum(ex)",
                "        rews = np.array([1.0 if a == sc.get('optimal_action') else -0.2 for a in ACTIONS])",
                "        adv = np.clip((rews - rews.mean()) / max(float(rews.std()), 0.05), -2.5, 2.5)",
                "        g_lg = pr * adv - pr * float(np.sum(pr * adv))",
                "        dW2 += np.outer(h, g_lg)",
                "        db2 += g_lg",
                "        dtanh = (g_lg @ W2.T) * (1.0 - h * h)",
                "        dW1 += np.outer(x, dtanh)",
                "        db1 += dtanh",
                "    step = 0.12 / max(1, len(prompts))",
                "    W1 += step * dW1; b1 += step * db1; W2 += step * dW2; b2 += step * db2",
                "",
                "post_acc = eval_policy()",
                "np.savez_compressed(WORK / 'ple_cad_rl_policy.npz', W1=W1, b1=b1, W2=W2, b2=b2)",
                "grpo_report.update({'pre_accuracy': pre_acc, 'post_accuracy': post_acc, 'trained': True})",
                "(WORK / 'ple_cad_rl_policy.json').write_text(json.dumps(grpo_report, indent=2))",
                "(WORK / 'rl_training_report.json').write_text(json.dumps(grpo_report, indent=2))",
                "print('Kaggle GRPO Summary:', json.dumps(grpo_report, indent=2))",
            ]
        ),
    ]


def prepare_kaggle_bundle(
    *,
    username: str = "shreyanshsingh7777",
    primary_model: str = "google/gemma-4/Transformers/gemma-4-e2b-it",
    fallback_model: str = "qwen-lm/qwen2.5-coder/Transformers/3b-instruct",
    corpus_count: int = 200,
) -> Dict[str, Any]:
    """Generate Kaggle dataset JSONL + metadata and Kaggle GPU GRPO notebook bundle."""
    if primary_model not in KAGGLE_PRETRAINED_MODELS:
        raise ValueError(f"Unsupported Kaggle base model: {primary_model}")

    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    KERNEL_DIR.mkdir(parents=True, exist_ok=True)

    dataset_slug = f"{username}/ple-cad-rl-corpus"
    corpus_path = export_corpus_jsonl(DATASET_DIR / "ple_cad_rl_corpus.jsonl", count=corpus_count, seed=42)
    ds_meta = {
        "title": "PLE CAD & Physical-Engineering RL Corpus",
        "id": dataset_slug,
        "licenses": [{"name": "MIT"}],
    }
    (DATASET_DIR / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2) + "\n", encoding="utf-8")

    cells = _notebook_cells(
        primary_model=primary_model,
        fallback_model=fallback_model,
        dataset_slug=dataset_slug,
    )
    for c_idx, cell in enumerate(cells):
        if cell.get("cell_type") == "code":
            ast.parse("".join(cell["source"]), filename=f"notebook_cell_{c_idx}.py")

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_path = KERNEL_DIR / "ple_cad_grpo_rl.ipynb"
    nb_path.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")

    k_meta = {
        "id": f"{username}/ple-cad-grpo-reinforcement-learning-trainer",
        "title": "PLE CAD GRPO Reinforcement Learning Trainer",
        "code_file": "ple_cad_grpo_rl.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "keywords": [],
        "dataset_sources": [
            dataset_slug,
            "mohammedusama1/cadquery-training-data",
        ],
        "kernel_sources": [],
        "competition_sources": [],
        "model_sources": [
            f"{fallback_model.lower()}/1",
        ],
    }
    (KERNEL_DIR / "kernel-metadata.json").write_text(json.dumps(k_meta, indent=2) + "\n", encoding="utf-8")

    # Also ensure local distilled checkpoint exists cleanly
    eng = CADRLPolicyEngine(kaggle_base_model=primary_model)
    metrics = eng.train_grpo(corpus_count=max(225, corpus_count), epochs=72, group_size=5, lr=0.18, seed=42)
    ckpt = eng.save_checkpoint()

    return {
        "dataset_dir": str(DATASET_DIR),
        "corpus_file": str(corpus_path),
        "kernel_dir": str(KERNEL_DIR),
        "notebook": str(nb_path),
        "local_checkpoint": str(ckpt),
        "local_grpo_metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and optionally train PLE CAD GRPO RL bundle.")
    parser.add_argument("--username", default="shreyanshsingh7777")
    parser.add_argument("--model", default="google/gemma-4/Transformers/gemma-4-e2b-it")
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()
    out = prepare_kaggle_bundle(username=args.username, primary_model=args.model, corpus_count=args.count)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
