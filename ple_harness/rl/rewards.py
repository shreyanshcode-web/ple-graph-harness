"""Verifiable CAD/BIM Reward Verifier matching the PLE gated scoring objective."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..engineering.cad_understanding import deep_parse_sculta_source
from ..engineering.physics_sim import simulate_physics_steps
from ..engineering.solvers import detect_3d_clashes


def compute_cad_rl_reward(
    *,
    candidate_objects: List[Dict[str, Any]],
    sculta_code: str = "",
    environment: str = "earth",
    solver_profile: str = "unreal_chaos",
    prompt: str = "",
    min_clearance_m: float = 0.05,
) -> Dict[str, Any]:
    """Evaluate a CAD assembly with deterministic geometry, clash, physics, and code rewards.

    Follows the PLE gated objective structure:
        score = 0.4 * p + 0.6 * G * O'
    where `p` is average soft check satisfaction, `G` in {0, 1} is the hard clash +
    physics feasibility gate, and `O'` scores clearance & sizing efficiency.
    """
    objs = candidate_objects or []
    if not objs:
        return {
            "reward": 0.0,
            "grpo_scalar": -1.0,
            "p_constraints": 0.0,
            "hard_gate_g": 0.0,
            "optimality_o": 0.0,
            "clash_free": False,
            "physics_stable": False,
            "syntax_clean": False,
            "hard_clash_count": 0,
            "max_stress_kpa": 0.0,
        }

    # 1. Geometry validity & dimension sanity
    valid_dims = 0
    total_vol = 0.0
    coded_count = 0
    for o in objs:
        bmin = o.get("min_xyz") or [0.0, 0.0, 0.0]
        bmax = o.get("max_xyz") or [0.0, 0.0, 0.0]
        if len(bmin) == 3 and len(bmax) == 3:
            dx = float(bmax[0]) - float(bmin[0])
            dy = float(bmax[1]) - float(bmin[1])
            dz = float(bmax[2]) - float(bmin[2])
            if dx > 0.005 and dy > 0.005 and dz > 0.005 and max(dx, dy, dz) <= 120.0:
                valid_dims += 1
                total_vol += dx * dy * dz
        if o.get("code_ref"):
            coded_count += 1

    geom_score = valid_dims / len(objs)
    code_score = coded_count / len(objs)

    # 2. Sculta syntax verification if source is provided
    if sculta_code.strip():
        sc_meta = deep_parse_sculta_source(sculta_code, "candidate.sculta")
        syntax_clean = bool(sc_meta.get("syntax_clean"))
        syntax_score = 1.0 if syntax_clean else 0.2
    else:
        syntax_clean = True
        syntax_score = 0.85

    # 3. Binary AABB 3D hard-clash gate
    clash_rep = detect_3d_clashes(objs, min_clearance_m=min_clearance_m)
    hard_clashes = int(clash_rep.get("hard_clash_count", 0))
    clash_warnings = int(clash_rep.get("clearance_warning_count", 0))
    clash_free = hard_clashes == 0

    # 4. Fast 30-step 6-DOF multi-physics stability check
    sim = simulate_physics_steps(
        objs,
        environment=environment,
        steps=30,
        solver_profile=solver_profile,
    )
    max_stress_kpa = float(sim.get("max_bearing_pressure_kpa", 0.0))
    max_vel = max((float(b.get("speed_m_s", 0.0)) for b in sim.get("bodies", [])), default=0.0)
    # Check flood submergence failure for electrical/mechanical pumps without plinth
    env_l = (environment or "earth").lower()
    submerged_hazard = False
    if env_l == "flood":
        for o in objs:
            if o.get("category") in ("pump", "panel", "duct") and float((o.get("min_xyz") or [0, 0, 0])[1]) < 1.8:
                if "plinth" not in str(o.get("name", "")).lower():
                    submerged_hazard = True
                    break

    physics_stable = max_stress_kpa < 2500.0 and max_vel < 6.5 and not submerged_hazard
    phys_score = 1.0 if physics_stable else (0.35 if not submerged_hazard else 0.15)

    p_val = 0.25 * geom_score + 0.25 * syntax_score + 0.25 * phys_score + 0.25 * code_score
    g_gate = 1.0 if (clash_free and physics_stable and geom_score >= 0.99) else 0.0

    # Optimality O': reward clash-free compact clearance without excessive volume blowup
    clearance_penalty = min(0.4, clash_warnings * 0.08)
    vol_efficiency = 1.0 - min(0.5, total_vol / 650.0)
    optimality_o = max(0.0, min(1.0, 0.75 * vol_efficiency + 0.25 - clearance_penalty))

    ple_score = round(0.4 * p_val + 0.6 * g_gate * optimality_o, 4)
    grpo_scalar = round(ple_score - (0.35 * hard_clashes) - (0.25 if submerged_hazard else 0.0), 4)

    return {
        "reward": ple_score,
        "grpo_scalar": grpo_scalar,
        "p_constraints": round(p_val, 4),
        "hard_gate_g": g_gate,
        "optimality_o": round(optimality_o, 4),
        "clash_free": clash_free,
        "physics_stable": physics_stable,
        "syntax_clean": syntax_clean,
        "hard_clash_count": hard_clashes,
        "max_stress_kpa": round(max_stress_kpa, 2),
        "submerged_hazard": submerged_hazard,
    }
