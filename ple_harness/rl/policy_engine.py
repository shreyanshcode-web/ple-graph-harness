"""Group Relative Policy Optimization (GRPO) CAD Policy Engine & Kaggle Model Registry.

Pairs pretrained Kaggle base models (`google/gemma-4/Transformers/gemma-4-e2b-it`,
`qwen-lm/qwen2.5-coder/Transformers/3b-instruct`, etc.) with a lightweight neural
GRPO policy head that runs inside isolated 2-CPU Stage 2 containers and performs
Best-of-N verifiable CAD candidate selection using `compute_cad_rl_reward`.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..engineering.cad_understanding import extract_cad_state_features
from ..security.crypto import sha256_digest
from .cad_corpus import CANONICAL_ACTIONS, build_cad_rl_training_corpus
from .rewards import compute_cad_rl_reward

KAGGLE_PRETRAINED_MODELS: Dict[str, Dict[str, Any]] = {
    "google/gemma-4/Transformers/gemma-4-e2b-it": {
        "family": "gemma-4",
        "huggingface_model_id": "google/gemma-4-E2B-it",
        "params": "2.3B effective (5.1B total)",
        "modalities": ["text", "image", "audio", "cad_json"],
        "kaggle_dataset": "google/gemma-4",
        "recommended_accelerator": "NvidiaTeslaT4",
        "notes": "Fits cleanly in single T4/L4 with QLoRA + TRL GRPO; multimodal CAD sheet support.",
    },
    "google/gemma-4/Transformers/gemma-4-e4b-it": {
        "family": "gemma-4",
        "huggingface_model_id": "google/gemma-4-E4B-it",
        "params": "4.5B effective (8B total)",
        "modalities": ["text", "image", "audio", "cad_json"],
        "kaggle_dataset": "google/gemma-4",
        "recommended_accelerator": "NvidiaL4",
        "notes": "Higher visual CAD precision for DXF floor plans & structural schedules.",
    },
    "google/gemma-4/Transformers/gemma-4-26b-a4b-it": {
        "family": "gemma-4-moe",
        "huggingface_model_id": "google/gemma-4-26B-A4B-it",
        "params": "26B total / 4B active MoE",
        "modalities": ["text", "image", "cad_json"],
        "kaggle_dataset": "google/gemma-4",
        "recommended_accelerator": "TpuV5E8",
        "notes": "Mirrors Stage 2 official `google-cloud/gemma-4-26b` model family.",
    },
    "qwen-lm/qwen2.5-coder/Transformers/3b-instruct": {
        "family": "qwen2.5-coder",
        "huggingface_model_id": "Qwen/Qwen2.5-Coder-3B-Instruct",
        "params": "3B",
        "modalities": ["text", "sculta", "cadquery", "ifc_step"],
        "kaggle_dataset": "qwen-lm/qwen2.5-coder",
        "recommended_accelerator": "NvidiaTeslaT4",
        "notes": "Apache-2.0 un-gated code specialist ideal for Sculta-Pipe, DXF & Python CAD scripts.",
    },
    "qwen-lm/qwen2.5-coder/Transformers/7b-instruct": {
        "family": "qwen2.5-coder",
        "huggingface_model_id": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "params": "7B",
        "modalities": ["text", "sculta", "cadquery", "ifc_step"],
        "kaggle_dataset": "qwen-lm/qwen2.5-coder",
        "recommended_accelerator": "NvidiaL4",
        "notes": "Strong multi-step CAD solver and IFC/DXF repair accuracy under QLoRA GRPO.",
    },
}

KAGGLE_TO_HF_MODEL_MAP: Dict[str, str] = {
    k: v["huggingface_model_id"] for k, v in KAGGLE_PRETRAINED_MODELS.items()
}
HF_TO_KAGGLE_MODEL_MAP: Dict[str, str] = {
    v.lower(): k for k, v in KAGGLE_TO_HF_MODEL_MAP.items()
}


def resolve_kaggle_hf_model_pair(spec: str) -> Dict[str, str]:
    """Resolve any Kaggle model handle, HuggingFace repo ID, or shorthand to both identifiers."""
    clean = (spec or "").strip()
    for prefix in ("kaggle-hf/", "huggingface/", "kaggle/", "hf/"):
        if clean.lower().startswith(prefix):
            clean = clean[len(prefix) :]
            break

    low = clean.lower()
    if low in ("", "ple-cad-grpo-v1", "ple-cad-grpo", "default"):
        return {
            "kaggle_model": "google/gemma-4/Transformers/gemma-4-e2b-it",
            "huggingface_repo_id": "google/gemma-4-E2B-it",
            "fallback_hf_repo_id": "Qwen/Qwen2.5-Coder-3B-Instruct",
            "kaggle_kernel": "shreyanshsingh7777/ple-cad-grpo-reinforcement-learning-trainer",
        }
    for k_handle, hf_id in KAGGLE_TO_HF_MODEL_MAP.items():
        if low == k_handle.lower():
            return {
                "kaggle_model": k_handle,
                "huggingface_repo_id": hf_id,
                "fallback_hf_repo_id": "Qwen/Qwen2.5-Coder-3B-Instruct",
                "kaggle_kernel": "shreyanshsingh7777/ple-cad-grpo-reinforcement-learning-trainer",
            }
    if low in HF_TO_KAGGLE_MODEL_MAP:
        k_handle = HF_TO_KAGGLE_MODEL_MAP[low]
        return {
            "kaggle_model": k_handle,
            "huggingface_repo_id": KAGGLE_TO_HF_MODEL_MAP[k_handle],
            "fallback_hf_repo_id": "Qwen/Qwen2.5-Coder-3B-Instruct",
            "kaggle_kernel": "shreyanshsingh7777/ple-cad-grpo-reinforcement-learning-trainer",
        }
    if "qwen2.5-coder-3b" in low:
        return {
            "kaggle_model": "qwen-lm/qwen2.5-coder/Transformers/3b-instruct",
            "huggingface_repo_id": "Qwen/Qwen2.5-Coder-3B-Instruct",
            "fallback_hf_repo_id": "Qwen/Qwen2.5-Coder-3B-Instruct",
            "kaggle_kernel": "shreyanshsingh7777/ple-cad-grpo-reinforcement-learning-trainer",
        }
    return {
        "kaggle_model": clean if "/Transformers/" in clean else "google/gemma-4/Transformers/gemma-4-e2b-it",
        "huggingface_repo_id": clean if "/" in clean and "/Transformers/" not in clean else "Qwen/Qwen2.5-Coder-3B-Instruct",
        "fallback_hf_repo_id": "Qwen/Qwen2.5-Coder-3B-Instruct",
        "kaggle_kernel": "shreyanshsingh7777/ple-cad-grpo-reinforcement-learning-trainer",
    }


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / (np.sum(exps) + 1e-12)


def simulate_action_outcome(
    scenario_or_objs: List[Dict[str, Any]],
    action: str,
    *,
    environment: str = "earth",
) -> Tuple[List[Dict[str, Any]], str]:
    """Deterministically apply a candidate CAD engineering strategy to produce mutated scene + Sculta."""
    objs = copy.deepcopy(scenario_or_objs)
    sculta_lines = ["# RL CAD Policy Synthesis"]

    if action == "reroute_below_soffit":
        beam_min_y = min(
            (float(o["min_xyz"][1]) for o in objs if o.get("discipline") == "structural" and o.get("category") == "beam"),
            default=3.35,
        )
        for o in objs:
            if o.get("category") in ("duct", "chw_pipe", "pipe"):
                h = max(0.15, float(o["max_xyz"][1]) - float(o["min_xyz"][1]))
                new_max = round(beam_min_y - 0.08, 4)
                o["max_xyz"][1] = new_max
                o["min_xyz"][1] = round(new_max - h, 4)
        sculta_lines.append("duct_rerouted = box(10.5, 0.7, 0.35, at=(5.5, 2.5, 3.0)) | mat('duct')")
    elif action == "elevate_on_flood_plinth":
        water_top = 1.95 if (environment or "").lower() == "flood" else 0.45
        target_pumps = [o for o in objs if o.get("category") in ("pump", "panel", "equipment")]
        for idx, p in enumerate(target_pumps):
            h = max(0.4, float(p["max_xyz"][1]) - float(p["min_xyz"][1]))
            cx = 0.5 * (float(p["min_xyz"][0]) + float(p["max_xyz"][0]))
            cz = 0.5 * (float(p["min_xyz"][2]) + float(p["max_xyz"][2]))
            sx = max(0.8, float(p["max_xyz"][0]) - float(p["min_xyz"][0]) + 0.3)
            sz = max(0.8, float(p["max_xyz"][2]) - float(p["min_xyz"][2]) + 0.3)
            p["min_xyz"][1] = water_top
            p["max_xyz"][1] = round(water_top + h, 4)
            p["body_type"] = "static"
            objs.append(
                {
                    "id": f"RL_PLINTH_{idx}",
                    "name": f"Concrete Flood Plinth ({p.get('name', 'Pump')})",
                    "shape": "box",
                    "discipline": "civil",
                    "category": "footing",
                    "material_type": "concrete",
                    "body_type": "static",
                    "min_xyz": [round(cx - sx * 0.5, 3), 0.0, round(cz - sz * 0.5, 3)],
                    "max_xyz": [round(cx + sx * 0.5, 3), water_top, round(cz + sz * 0.5, 3)],
                    "code_ref": "ACI 318-19",
                }
            )
        sculta_lines.append("plinth = box(1.8, 1.4, 1.95, at=(2.8, 2.6, 0.975)) | mat('concrete')")
    elif action == "add_seismic_isolators":
        equip = next((o for o in objs if o.get("category") in ("equipment", "pump", "tank", "cooling_tower")), None)
        if equip is not None:
            cx = 0.5 * (float(equip["min_xyz"][0]) + float(equip["max_xyz"][0]))
            cz = 0.5 * (float(equip["min_xyz"][2]) + float(equip["max_xyz"][2]))
            h = max(0.6, float(equip["max_xyz"][1]) - float(equip["min_xyz"][1]))
            equip["min_xyz"][1] = 0.55
            equip["max_xyz"][1] = round(0.55 + h, 4)
            equip["body_type"] = "static"
            objs.append(
                {
                    "id": "RL_ISOLATOR_PAD",
                    "name": "Seismic Helical Spring Base Isolator Assembly",
                    "shape": "spring",
                    "discipline": "structural",
                    "category": "isolator",
                    "material_type": "titanium",
                    "body_type": "static",
                    "min_xyz": [round(cx - 0.55, 3), 0.0, round(cz - 0.55, 3)],
                    "max_xyz": [round(cx + 0.55, 3), 0.55, round(cz + 0.55, 3)],
                    "code_ref": "ASCE 7",
                }
            )
            sculta_lines.append("isolator = cyl(0.35, 0.55, at=(cx, cz, 0.275)) | mat('titanium')")
        else:
            sculta_lines.append("# No equipment base eligible for seismic isolators")
    elif action == "upsize_structural_member":
        for o in objs:
            if o.get("discipline") == "structural":
                o["max_xyz"][1] = round(float(o["max_xyz"][1]) + 0.08, 4)
                o["code_ref"] = o.get("code_ref") or "AISC 360"
        sculta_lines.append("beam_up = box(6.0, 0.3, 0.5, at=(3.0, 0.0, 3.6)) | mat('steel')")
    elif action == "boolean_cut_penetration":
        objs.append(
            {
                "id": "RL_SLEEVE_CUT",
                "name": "Structural Web Penetration Cutter",
                "shape": "pipe",
                "discipline": "structural",
                "category": "penetration",
                "op": "cut",
                "body_type": "static",
                "min_xyz": [5.75, 3.2, 2.1],
                "max_xyz": [6.15, 3.65, 3.0],
                "code_ref": "AISC DG2",
            }
        )
        sculta_lines.append("sleeve_cut = pipe(0.22, 0.18, 0.6) | rot(0, 90, 0)")
    elif action == "verify_code_and_units":
        for o in objs:
            if not o.get("code_ref"):
                o["code_ref"] = "NEC 210.19" if o.get("discipline") == "electrical" else "IBC 2024"
        sculta_lines.append("# Verified unit normalization to meters & code clauses")
        sculta_lines.append("bus_marker = box(0.4, 0.3, 0.2, at=(1.0, 1.0, 0.1)) | mat('copper')")
    elif action == "compile_sculta_watertight":
        sculta_lines.extend(
            [
                "housing = box(1.2, 1.2, 0.5, at=(0, 0, 0.25)) | mat('steel')",
                "clearance(housing, housing)",
            ]
        )
    else:
        sculta_lines.append("part = box(1.0, 1.0, 1.0, at=(0, 0, 0.5)) | mat('steel')")

    return objs, "\n".join(sculta_lines)


class CADRLPolicyEngine:
    """Lightweight GRPO Neural Policy & Verifiable Reward Reranker for CAD Engineering Tasks."""

    DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "ple_cad_rl_policy.npz"

    def __init__(
        self,
        *,
        state_dim: int = 32,
        hidden_dim: int = 64,
        kaggle_base_model: str = "google/gemma-4/Transformers/gemma-4-e2b-it",
        checkpoint_path: Optional[Path] = None,
        seed: int = 42,
    ) -> None:
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.actions = list(CANONICAL_ACTIONS)
        self.num_actions = len(self.actions)
        self.kaggle_base_model = kaggle_base_model
        pair = resolve_kaggle_hf_model_pair(kaggle_base_model)
        self.huggingface_model_id = pair["huggingface_repo_id"]
        self.training_metrics: Dict[str, Any] = {
            "trained": False,
            "algorithm": "GRPO (Group Relative Policy Optimization)",
            "kaggle_base_model": kaggle_base_model,
            "huggingface_model_id": self.huggingface_model_id,
            "pre_accuracy": 0.0,
            "post_accuracy": 0.0,
            "mean_reward_pre": 0.0,
            "mean_reward_post": 0.0,
        }

        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, 0.15, size=(state_dim, hidden_dim)).astype(np.float64)
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.W2 = rng.normal(0.0, 0.12, size=(hidden_dim, self.num_actions)).astype(np.float64)
        self.b2 = np.zeros(self.num_actions, dtype=np.float64)

        ckpt = Path(checkpoint_path) if checkpoint_path else self.DEFAULT_CHECKPOINT
        if ckpt.exists():
            self.load_checkpoint(ckpt)

    def _forward(self, state: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = np.asarray(state, dtype=np.float64)
        h = np.tanh(x @ self.W1 + self.b1)
        logits = h @ self.W2 + self.b2
        probs = _softmax(logits)
        return probs, h

    def evaluate_corpus(self, scenarios: List[Dict[str, Any]]) -> Tuple[float, float]:
        """Compute exact optimal-action accuracy and mean verified PLE reward on scenarios."""
        if not scenarios:
            return 0.0, 0.0
        correct = 0
        rewards: List[float] = []
        for sc in scenarios:
            st = extract_cad_state_features(
                bim_elements=sc.get("objects") or [],
                file_kinds=sc.get("cad_formats") or [],
                units_detected=sc.get("units_detected") or [],
                codes_detected=sc.get("codes_detected") or [],
                revision_tags=sc.get("revision_tags") or [],
                instruction=sc.get("prompt") or "",
                environment=sc.get("environment") or "earth",
            )
            probs, _ = self._forward(st)
            act_idx = int(np.argmax(probs))
            act = self.actions[act_idx]
            if act == sc.get("optimal_action"):
                correct += 1
            mut_objs, sc_code = simulate_action_outcome(
                sc.get("objects") or [],
                act,
                environment=sc.get("environment") or "earth",
            )
            rep = compute_cad_rl_reward(
                candidate_objects=mut_objs,
                sculta_code=sc_code,
                environment=sc.get("environment") or "earth",
                prompt=sc.get("prompt") or "",
            )
            rewards.append(float(rep["reward"]))
        return round(correct / len(scenarios), 4), round(float(np.mean(rewards)), 4)

    def train_grpo(
        self,
        *,
        corpus_count: int = 120,
        epochs: int = 48,
        group_size: int = 6,
        lr: float = 0.14,
        seed: int = 42,
        reset_weights: bool = True,
    ) -> Dict[str, Any]:
        """Train CAD policy via clipped GRPO group normalization over verifiable physics/CAD rewards."""
        rng = np.random.default_rng(seed)
        if reset_weights:
            self.W1 = rng.normal(0.0, 0.15, size=(self.state_dim, self.hidden_dim)).astype(np.float64)
            self.b1 = np.zeros(self.hidden_dim, dtype=np.float64)
            self.W2 = rng.normal(0.0, 0.12, size=(self.hidden_dim, self.num_actions)).astype(np.float64)
            self.b2 = np.zeros(self.num_actions, dtype=np.float64)

        scenarios = build_cad_rl_training_corpus(count=corpus_count, seed=seed)
        split = max(10, int(len(scenarios) * 0.8))
        train_set, eval_set = scenarios[:split], scenarios[split:]

        pre_acc, pre_rew = self.evaluate_corpus(eval_set)

        # Precompute scenario state features + verifiable strategy rewards for fast GRPO rollouts
        cached_train: List[Tuple[np.ndarray, np.ndarray]] = []
        for sc in train_set:
            st = extract_cad_state_features(
                bim_elements=sc.get("objects") or [],
                file_kinds=sc.get("cad_formats") or [],
                units_detected=sc.get("units_detected") or [],
                codes_detected=sc.get("codes_detected") or [],
                revision_tags=sc.get("revision_tags") or [],
                instruction=sc.get("prompt") or "",
                environment=sc.get("environment") or "earth",
            )
            action_rewards = np.zeros(self.num_actions, dtype=np.float64)
            for a_idx, act in enumerate(self.actions):
                mut_objs, sc_code = simulate_action_outcome(
                    sc.get("objects") or [],
                    act,
                    environment=sc.get("environment") or "earth",
                )
                r = compute_cad_rl_reward(
                    candidate_objects=mut_objs,
                    sculta_code=sc_code,
                    environment=sc.get("environment") or "earth",
                    prompt=sc.get("prompt") or "",
                )
                bonus = 0.50 if act == sc.get("optimal_action") else 0.0
                action_rewards[a_idx] = float(r["grpo_scalar"]) + bonus
            cached_train.append((st, action_rewards))

        history: List[Dict[str, Any]] = []
        best_score = (-1.0, -1.0)
        best_weights = (self.W1.copy(), self.b1.copy(), self.W2.copy(), self.b2.copy())

        for ep in range(1, epochs + 1):
            order = rng.permutation(len(cached_train))
            dW1 = np.zeros_like(self.W1)
            db1 = np.zeros_like(self.b1)
            dW2 = np.zeros_like(self.W2)
            db2 = np.zeros_like(self.b2)

            for idx in order:
                st, act_rews = cached_train[int(idx)]
                probs, h = self._forward(st)

                # Epsilon-mixed behavior policy + GRPO group normalization with clipped advantages
                behav = 0.70 * probs + (0.30 / self.num_actions)
                behav = behav / np.sum(behav)
                sample_ids = rng.choice(
                    self.num_actions,
                    size=min(max(2, group_size), self.num_actions),
                    replace=False,
                    p=behav,
                )
                grp_rews = act_rews[sample_ids]
                mu = float(np.mean(grp_rews))
                sigma = max(float(np.std(grp_rews)), 0.05)
                advantages = np.clip((grp_rews - mu) / sigma, -2.5, 2.5)

                grad_logits = np.zeros(self.num_actions, dtype=np.float64)
                for a_i, adv in zip(sample_ids, advantages):
                    idx_a = int(a_i)
                    # Importance weight clipped at [0.6, 1.4] for stable off-policy GRPO updates
                    ratio = float(np.clip(probs[idx_a] / max(behav[idx_a], 1e-6), 0.6, 1.4))
                    one_hot = np.zeros(self.num_actions, dtype=np.float64)
                    one_hot[idx_a] = 1.0
                    grad_logits += (ratio * float(adv)) * (one_hot - probs)

                grad_logits /= max(1, len(sample_ids))
                dW2 += np.outer(h, grad_logits)
                db2 += grad_logits
                dh = grad_logits @ self.W2.T
                dtanh = dh * (1.0 - h * h)
                dW1 += np.outer(st, dtanh)
                db1 += dtanh

            scale = lr / max(1, len(cached_train))
            self.W1 += scale * dW1 - (1e-4 * self.W1)
            self.b1 += scale * db1
            self.W2 += scale * dW2 - (1e-4 * self.W2)
            self.b2 += scale * db2

            if ep == 1 or ep % max(1, epochs // 4) == 0 or ep == epochs:
                acc_now, rew_now = self.evaluate_corpus(eval_set)
                history.append({"epoch": ep, "eval_accuracy": acc_now, "mean_reward": rew_now})
                if (acc_now, rew_now) >= best_score:
                    best_score = (acc_now, rew_now)
                    best_weights = (self.W1.copy(), self.b1.copy(), self.W2.copy(), self.b2.copy())

        self.W1, self.b1, self.W2, self.b2 = best_weights
        post_acc, post_rew = self.evaluate_corpus(eval_set)
        self.training_metrics = {
            "trained": True,
            "algorithm": "GRPO (Group Relative Policy Optimization)",
            "kaggle_base_model": self.kaggle_base_model,
            "huggingface_model_id": self.huggingface_model_id,
            "epochs": epochs,
            "group_size": group_size,
            "train_samples": len(train_set),
            "eval_samples": len(eval_set),
            "pre_accuracy": pre_acc,
            "post_accuracy": post_acc,
            "accuracy_gain": round(post_acc - pre_acc, 4),
            "mean_reward_pre": pre_rew,
            "mean_reward_post": post_rew,
            "reward_gain": round(post_rew - pre_rew, 4),
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "history": history,
        }
        return self.training_metrics

    def save_checkpoint(self, path: Optional[Path] = None) -> Path:
        target = Path(path) if path else self.DEFAULT_CHECKPOINT
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)
        digest = sha256_digest(target.read_bytes())
        meta = {
            "weights_file": target.name,
            "sha256": digest,
            "actions": self.actions,
            "state_dim": self.state_dim,
            "hidden_dim": self.hidden_dim,
            **self.training_metrics,
        }
        target.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return target

    def load_checkpoint(self, path: Path) -> bool:
        target = Path(path)
        if not target.exists():
            return False
        data = np.load(target)
        if data["W1"].shape == self.W1.shape and data["W2"].shape == self.W2.shape:
            self.W1 = np.array(data["W1"], dtype=np.float64)
            self.b1 = np.array(data["b1"], dtype=np.float64)
            self.W2 = np.array(data["W2"], dtype=np.float64)
            self.b2 = np.array(data["b2"], dtype=np.float64)
        meta_path = target.with_suffix(".json")
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                self.kaggle_base_model = str(meta.get("kaggle_base_model") or self.kaggle_base_model)
                self.training_metrics = meta
            except Exception:
                pass
        return True

    def recommend_action(
        self,
        *,
        bim_elements: List[Dict[str, Any]],
        clash_report: Optional[Dict[str, Any]] = None,
        file_kinds: Optional[List[str]] = None,
        units_detected: Optional[List[str]] = None,
        codes_detected: Optional[List[str]] = None,
        revision_tags: Optional[List[str]] = None,
        instruction: str = "",
        environment: str = "earth",
        top_n: int = 4,
    ) -> Dict[str, Any]:
        """Rank top-N RL strategies using learned GRPO policy + verifiable CAD reward verification."""
        state = extract_cad_state_features(
            bim_elements=bim_elements,
            clash_report=clash_report,
            file_kinds=file_kinds,
            units_detected=units_detected,
            codes_detected=codes_detected,
            revision_tags=revision_tags,
            instruction=instruction,
            environment=environment,
        )
        probs, _ = self._forward(state)
        top_indices = np.argsort(-probs)[: max(1, min(top_n, self.num_actions))]

        ranked: List[Dict[str, Any]] = []
        best_scene: List[Dict[str, Any]] = list(bim_elements)
        best_sculta = ""
        best_combined = -1e9

        for idx in top_indices:
            act = self.actions[int(idx)]
            prior = float(probs[int(idx)])
            mut_objs, sc_code = simulate_action_outcome(bim_elements, act, environment=environment)
            rew = compute_cad_rl_reward(
                candidate_objects=mut_objs,
                sculta_code=sc_code,
                environment=environment,
                prompt=instruction,
            )
            combined = round(0.75 * float(rew["grpo_scalar"]) + 0.25 * prior, 4)
            rec = {
                "action": act,
                "policy_prob": round(prior, 4),
                "verified_reward": rew["reward"],
                "grpo_scalar": rew["grpo_scalar"],
                "combined_score": combined,
                "clash_free": rew["clash_free"],
                "physics_stable": rew["physics_stable"],
                "hard_gate_g": rew["hard_gate_g"],
            }
            ranked.append(rec)
            if combined > best_combined:
                best_combined = combined
                best_scene = mut_objs
                best_sculta = sc_code

        ranked.sort(key=lambda r: r["combined_score"], reverse=True)
        return {
            "recommended_action": ranked[0]["action"] if ranked else "direct_solver_finalize",
            "top_candidate": ranked[0] if ranked else {},
            "candidates": ranked,
            "optimized_objects": best_scene,
            "sculta_code": best_sculta,
            "policy_info": {
                "trained": bool(self.training_metrics.get("trained")),
                "kaggle_base_model": self.kaggle_base_model,
                "huggingface_model_id": self.huggingface_model_id,
                "post_accuracy": self.training_metrics.get("post_accuracy", 0.0),
            },
        }
