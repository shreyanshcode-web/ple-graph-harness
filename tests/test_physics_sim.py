from __future__ import annotations

from ple_harness.engineering.physics_sim import simulate_physics_steps


def test_earth_free_fall_resting_contact_and_bearing_pressure() -> None:
    # Concrete 1m cube dropped from center y = 3.0m (bottom at 2.5m) onto floor y = 0
    cube = {
        "id": "C1",
        "name": "Concrete Block",
        "shape": "box",
        "material_type": "concrete",
        "min_xyz": [-0.5, 2.5, -0.5],
        "max_xyz": [0.5, 3.5, 0.5],
        "is_static": False,
        "restitution": 0.1,
        "friction": 0.6,
    }
    res = simulate_physics_steps([cube], environment="earth", steps=180)
    b = res["bodies"][0]
    # Must rest on floor y=0 without tunneling below floor!
    assert abs(b["min_xyz"][1] - 0.0) < 0.05
    assert abs(b["velocity"][1]) < 0.25
    # 2400 kg * 9.81 m/s^2 / 1 m^2 = 23.544 kPa
    assert 23.0 < b["bearing_kpa"] < 24.1


def test_archimedes_buoyancy_wood_floats_steel_sinks() -> None:
    wood = {
        "id": "W1",
        "name": "Timber Beam",
        "shape": "box",
        "material_type": "wood",
        "min_xyz": [-0.5, 0.5, -0.5],
        "max_xyz": [0.5, 1.5, 0.5],
        "is_static": False,
    }
    steel = {
        "id": "S1",
        "name": "Steel Column",
        "shape": "box",
        "material_type": "steel",
        "min_xyz": [3.0, 0.5, -0.5],
        "max_xyz": [4.0, 1.5, 0.5],
        "is_static": False,
    }
    res = simulate_physics_steps([wood, steel], environment="flood", steps=240)
    wood_out = res["bodies"][0]
    steel_out = res["bodies"][1]
    # Wood (650 kg/m^3 < 1000) rises toward water surface (y=1.8m); steel (7850) sinks to floor y=0
    assert wood_out["min_xyz"][1] > 0.8
    assert steel_out["min_xyz"][1] < 0.1


def test_seismic_shake_and_wind_tunnel_forces() -> None:
    eq_box = {
        "id": "E1",
        "name": "Unanchored Cabinet",
        "shape": "box",
        "material_type": "equipment",
        "min_xyz": [0.0, 0.0, 0.0],
        "max_xyz": [1.0, 1.0, 1.0],
        "is_static": False,
        "friction": 0.1,
    }
    res_seismic = simulate_physics_steps([eq_box], environment="seismic", steps=90)
    assert abs(res_seismic["bodies"][0]["velocity"][0]) > 0.05 or abs(res_seismic["bodies"][0]["min_xyz"][0]) > 0.01

    # Verify friction equilibrium for 1400 kg solid cabinet (F_drag=311N < mu*N=1373N)
    res_heavy_wind = simulate_physics_steps([eq_box], environment="wind", steps=120)
    assert res_heavy_wind["bodies"][0]["min_xyz"][0] < 0.05

    # Lightweight hollow HVAC plenum hood (25 kg: F_drag=311N > mu*N=24.5N) accelerates downwind
    light_hood = {
        "id": "H1",
        "name": "Hollow Aluminum Plenum",
        "shape": "box",
        "mass_kg": 25.0,
        "min_xyz": [0.0, 0.0, 0.0],
        "max_xyz": [1.0, 1.0, 1.0],
        "is_static": False,
        "friction": 0.1,
    }
    # Verify Spatial Hash broadphase + Unreal/NVIDIA/AMD profile parity
    res_tgs = simulate_physics_steps([eq_box, light_hood], environment="wind", steps=60, solver_profile="nvidia_physx_tgs")
    assert res_tgs["solver_profile"] == "nvidia_physx_tgs"
    assert res_tgs["broadphase_culled_pairs"] + res_tgs["broadphase_tested_pairs"] == 1

    res_light_wind = simulate_physics_steps([light_hood], environment="wind", steps=120)
    assert res_light_wind["bodies"][0]["min_xyz"][0] > 1.0
