"""Reinforcement Learning (GRPO) CAD Policy & Verifiable Reward Oracle."""

from .cad_corpus import CANONICAL_ACTIONS, build_cad_rl_training_corpus, export_corpus_jsonl
from .policy_engine import (
    HF_TO_KAGGLE_MODEL_MAP,
    KAGGLE_PRETRAINED_MODELS,
    KAGGLE_TO_HF_MODEL_MAP,
    CADRLPolicyEngine,
    resolve_kaggle_hf_model_pair,
    simulate_action_outcome,
)
from .rewards import compute_cad_rl_reward

__all__ = [
    "CADRLPolicyEngine",
    "CANONICAL_ACTIONS",
    "HF_TO_KAGGLE_MODEL_MAP",
    "KAGGLE_PRETRAINED_MODELS",
    "KAGGLE_TO_HF_MODEL_MAP",
    "build_cad_rl_training_corpus",
    "compute_cad_rl_reward",
    "export_corpus_jsonl",
    "resolve_kaggle_hf_model_pair",
    "simulate_action_outcome",
]
