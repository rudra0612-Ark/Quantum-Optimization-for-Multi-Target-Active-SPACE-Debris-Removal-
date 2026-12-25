"""Pytest suite for Stages 6 & 7: Dynamic obstacle avoidance and 3D animation."""

from __future__ import annotations

import numpy as np

from src.orbits import get_catalog
from src.planner import plan_mission
from src.avoidance import (
    DynamicObstacle,
    apply_dynamic_avoidance,
    default_dynamic_obstacles,
    detect_conflicts,
)
from src.visualize import animate_mission


def test_dynamic_obstacle_conflict_detected_and_replanned():
    """A crossing dynamic obstacle must trigger conflict detection and RRT* detour."""
    cat = get_catalog(4)
    route = [0, 3, 1, 4, 2]
    hops = plan_mission(cat, route, a_max_m_s2=80.0, seed=7)
    dyn_obs = default_dynamic_obstacles(hops)

    # At least one conflict should be detected on hop 0
    conflicts = detect_conflicts(hops[0], dyn_obs)
    assert len(conflicts) >= 1

    updated_hops, events = apply_dynamic_avoidance(hops, dyn_obs, a_max_m_s2=80.0, seed=7)
    assert len(events) >= 1
    assert len(updated_hops) == len(hops)
    # Continuous mission timestamps must be preserved
    for h1, h2 in zip(updated_hops, updated_hops[1:]):
        assert np.isclose(h1.times_s[-1], h2.times_s[0], atol=1e-6)


def test_animate_mission_creates_gif(tmp_path):
    """animate_mission must render and save a non-empty 3D mission GIF."""
    cat = get_catalog(3)
    route = [0, 3, 1, 2]
    hops = plan_mission(cat, route, a_max_m_s2=80.0, seed=3)
    dyn_obs = default_dynamic_obstacles(hops)
    updated_hops, _ = apply_dynamic_avoidance(hops, dyn_obs, a_max_m_s2=80.0, seed=3)

    gif_path = tmp_path / "mission_test.gif"
    saved = animate_mission(
        cat, route, updated_hops, dyn_obstacles=dyn_obs,
        save_path=gif_path, fps=10, n_frames=16, show=False,
    )
    assert saved.exists()
    assert saved.stat().st_size > 20_000
