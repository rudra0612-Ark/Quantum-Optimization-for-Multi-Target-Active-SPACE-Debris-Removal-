"""Pytest suite for Stage 5: 3D RRT* path planner with thruster limits."""

from __future__ import annotations

import numpy as np

from src.orbits import R_E, get_catalog
from src.planner import SphereObstacle, plan_hop, plan_mission, rrt_star_3d


def test_rrt_star_avoids_obstacle_and_respects_thruster_limit():
    """RRT* must find a collision-free detour around a blocking sphere within a_max."""
    start = np.array([R_E + 780.0, -1500.0, 0.0])
    goal = np.array([R_E + 780.0, 1500.0, 0.0])
    blocker = SphereObstacle(center=np.array([R_E + 780.0, 0.0, 0.0]), radius_km=600.0, name="Blocker")

    a_max = 80.0  # m/s^2
    waypoints, n_nodes, peak_acc = rrt_star_3d(
        start=start,
        goal=goal,
        obstacles=[blocker],
        v_nom_km_s=7.5,
        a_max_m_s2=a_max,
        max_iter=400,
        seed=42,
    )
    assert n_nodes > 2
    assert np.allclose(waypoints[0], start)
    assert np.allclose(waypoints[-1], goal)
    assert peak_acc <= a_max + 1e-6

    # Verify no waypoint lies inside the blocking sphere
    dists = np.linalg.norm(waypoints - blocker.center[None, :], axis=1)
    assert np.all(dists > blocker.radius_km - 1e-6)


def test_plan_hop_nominal_and_with_obstacle():
    """plan_hop works both on clear orbital arcs and when forced to detour."""
    cat = get_catalog(4)
    hop_clear = plan_hop(cat[0], cat[3], t_start=0.0, a_max_m_s2=80.0)
    assert hop_clear.from_id == 0 and hop_clear.to_id == 3
    assert hop_clear.dv_km_s > 0.0
    assert len(hop_clear.waypoints) >= 10

    # Place an obstacle directly on the midpoint of the clear guide arc
    mid_pt = hop_clear.waypoints[len(hop_clear.waypoints) // 2]
    obs = SphereObstacle(center=mid_pt.copy(), radius_km=500.0, name="DebrisCloud")
    hop_detour = plan_hop(cat[0], cat[3], t_start=0.0, a_max_m_s2=80.0, obstacles=[obs], seed=7)
    assert hop_detour.dv_km_s >= hop_clear.dv_km_s
    assert hop_detour.max_accel_m_s2 <= 80.0 + 1e-6


def test_plan_mission_chains_times_and_waypoints():
    """plan_mission chains consecutive hops with continuous mission timestamps."""
    cat = get_catalog(4)
    route = [0, 3, 1, 4, 2]
    hops = plan_mission(cat, route, a_max_m_s2=80.0)

    assert len(hops) == 4
    for h1, h2 in zip(hops, hops[1:]):
        assert np.isclose(h1.times_s[-1], h2.times_s[0], atol=1e-6)
        assert h1.to_id == h2.from_id
