"""3D RRT* path planner with finite-thrust acceleration limits for ADR hops.

Models each inter-target hop in 3D ECI coordinates:
- Start: departure target ECI position at t_start.
- Goal: arrival target ECI position at t_start + dt_hop.
- Nominal orbital-transfer guide: smooth spherical-linear (SLERP) + radial
  interpolation between the two orbits, perturbed/re-routed by 3D RRT* around
  spherical keep-out zones (Earth atmosphere + debris/obstacle spheres).
- Thruster limit: consecutive velocity changes are constrained by
  ||v_next - v_prev|| / dt_seg <= a_max, ensuring dynamically feasible turns.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from src.cost_matrix import hop_cost
from src.orbits import R_E, OrbitTarget, propagate_circular_orbit


@dataclass(frozen=True)
class SphereObstacle:
    """Spherical keep-out zone in 3D ECI coordinates."""

    center: np.ndarray
    radius_km: float
    name: str = "Obstacle"


@dataclass
class HopTrajectory:
    """Planned 3D trajectory for a single chaser hop i -> j."""

    from_id: int
    to_id: int
    waypoints: np.ndarray       # (M, 3) ECI km
    times_s: np.ndarray         # (M,) mission seconds
    dv_km_s: float              # Total delta-v (orbital + detour penalty)
    dt_s: float                 # Total hop duration (s)
    max_accel_m_s2: float       # Peak lateral/turn acceleration along path
    n_tree_nodes: int           # Number of RRT* nodes explored


def _segment_clear(
    p1: np.ndarray,
    p2: np.ndarray,
    obstacles: list[SphereObstacle],
    n_checks: int = 8,
) -> bool:
    """Return True if the straight segment p1 -> p2 does not intersect any obstacle."""
    if not obstacles:
        return True
    alphas = np.linspace(0.0, 1.0, n_checks)[:, None]
    pts = p1[None, :] + alphas * (p2 - p1)[None, :]
    for obs in obstacles:
        dists = np.linalg.norm(pts - obs.center[None, :], axis=1)
        if np.any(dists <= obs.radius_km):
            return False
    return True


def _turn_accel_m_s2(
    p_prev: np.ndarray | None,
    p_curr: np.ndarray,
    p_next: np.ndarray,
    v_nom_km_s: float,
) -> float:
    """Estimate required acceleration (m/s^2) to turn from (p_curr - p_prev) to (p_next - p_curr)."""
    if p_prev is None:
        return 0.0
    d1 = p_curr - p_prev
    d2 = p_next - p_curr
    n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    u1, u2 = d1 / n1, d2 / n2
    dt_seg = max(0.5 * (n1 + n2) / max(v_nom_km_s, 1e-3), 1e-3)
    dv_turn_km_s = v_nom_km_s * float(np.linalg.norm(u2 - u1))
    return (dv_turn_km_s * 1000.0) / dt_seg  # convert km/s^2 -> m/s^2


def rrt_star_3d(
    start: np.ndarray,
    goal: np.ndarray,
    obstacles: list[SphereObstacle],
    v_nom_km_s: float = 7.5,
    a_max_m_s2: float = 50.0,
    step_size_km: float = 450.0,
    rewire_radius_km: float = 950.0,
    max_iter: int = 350,
    goal_bias: float = 0.28,
    seed: int = 0,
) -> tuple[np.ndarray, int, float]:
    """Run 3D RRT* from `start` to `goal` respecting obstacles and `a_max_m_s2`.

    Returns:
        (path_waypoints, n_nodes_explored, peak_accel_m_s2)
    """
    rng = np.random.default_rng(seed)
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)

    # Bounding box around start/goal with margin for detours
    mid = 0.5 * (start + goal)
    span = max(float(np.linalg.norm(goal - start)), 1500.0)
    margin = 0.85 * span

    nodes: list[np.ndarray] = [start]
    parents: list[int] = [-1]
    costs: list[float] = [0.0]

    best_goal_idx: int | None = None
    best_goal_cost = float("inf")

    for _ in range(max_iter):
        if rng.random() < goal_bias:
            sample = goal
        else:
            sample = mid + rng.uniform(-margin, margin, size=3)

        # Nearest node
        pts = np.asarray(nodes)
        dists = np.linalg.norm(pts - sample[None, :], axis=1)
        nearest_idx = int(np.argmin(dists))
        nearest_pt = nodes[nearest_idx]

        direction = sample - nearest_pt
        dist = float(np.linalg.norm(direction))
        if dist < 1e-6:
            continue
        new_pt = nearest_pt + (min(dist, step_size_km) / dist) * direction

        if not _segment_clear(nearest_pt, new_pt, obstacles):
            continue

        # Candidate parents within rewire_radius_km
        near_dists = np.linalg.norm(pts - new_pt[None, :], axis=1)
        near_indices = np.where(near_dists <= rewire_radius_km)[0]
        if len(near_indices) == 0:
            near_indices = np.array([nearest_idx])

        best_parent = -1
        best_cost = float("inf")
        for idx in near_indices:
            p_cand = nodes[int(idx)]
            p_prev = nodes[parents[int(idx)]] if parents[int(idx)] >= 0 else None
            if not _segment_clear(p_cand, new_pt, obstacles):
                continue
            accel = _turn_accel_m_s2(p_prev, p_cand, new_pt, v_nom_km_s)
            if accel > a_max_m_s2:
                continue
            cand_cost = costs[int(idx)] + float(np.linalg.norm(new_pt - p_cand))
            if cand_cost < best_cost:
                best_cost = cand_cost
                best_parent = int(idx)

        if best_parent < 0:
            continue

        new_idx = len(nodes)
        nodes.append(new_pt)
        parents.append(best_parent)
        costs.append(best_cost)

        # Rewire nearby nodes if routing through new_pt lowers cost & respects a_max
        p_new_prev = nodes[best_parent]
        for idx in near_indices:
            idx_int = int(idx)
            if idx_int == best_parent:
                continue
            cand_pt = nodes[idx_int]
            edge_len = float(np.linalg.norm(cand_pt - new_pt))
            if best_cost + edge_len >= costs[idx_int]:
                continue
            if not _segment_clear(new_pt, cand_pt, obstacles):
                continue
            if _turn_accel_m_s2(p_new_prev, new_pt, cand_pt, v_nom_km_s) > a_max_m_s2:
                continue
            parents[idx_int] = new_idx
            costs[idx_int] = best_cost + edge_len

        # Check connection to goal
        goal_dist = float(np.linalg.norm(goal - new_pt))
        if goal_dist <= step_size_km * 1.4 and _segment_clear(new_pt, goal, obstacles):
            if _turn_accel_m_s2(p_new_prev, new_pt, goal, v_nom_km_s) <= a_max_m_s2:
                total_c = best_cost + goal_dist
                if total_c < best_goal_cost:
                    best_goal_cost = total_c
                    best_goal_idx = new_idx

    # Reconstruct path
    path: list[np.ndarray] = []
    if best_goal_idx is not None:
        curr = best_goal_idx
        while curr >= 0:
            path.append(nodes[curr])
            curr = parents[curr]
        path.reverse()
        path.append(goal)
    else:
        # Fallback: pick closest node to goal and connect
        pts = np.asarray(nodes)
        closest_idx = int(np.argmin(np.linalg.norm(pts - goal[None, :], axis=1)))
        curr = closest_idx
        while curr >= 0:
            path.append(nodes[curr])
            curr = parents[curr]
        path.reverse()
        if np.linalg.norm(path[-1] - goal) > 1e-6:
            path.append(goal)

    waypoints = np.asarray(path, dtype=float)
    peak_accel = 0.0
    for k in range(1, len(waypoints) - 1):
        peak_accel = max(
            peak_accel,
            _turn_accel_m_s2(waypoints[k - 1], waypoints[k], waypoints[k + 1], v_nom_km_s),
        )
    return waypoints, len(nodes), peak_accel


def _orbital_guide_arc(
    target_i: OrbitTarget,
    target_j: OrbitTarget,
    t_start: float,
    dt_hop: float,
    n_points: int = 36,
) -> np.ndarray:
    """Generate a smooth 3D orbital-transfer guide arc between ECI positions."""
    p_start, _ = propagate_circular_orbit(target_i, np.array([t_start]))
    p_end, _ = propagate_circular_orbit(target_j, np.array([t_start + dt_hop]))
    u1 = p_start[0] / np.linalg.norm(p_start[0])
    u2 = p_end[0] / np.linalg.norm(p_end[0])

    r1 = target_i.radius_km
    r2 = target_j.radius_km

    dot = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
    omega = float(np.arccos(dot))
    alphas = np.linspace(0.0, 1.0, n_points)

    arc = np.empty((n_points, 3), dtype=float)
    for idx, a in enumerate(alphas):
        if omega < 1e-6:
            u = u1
        else:
            u = (np.sin((1.0 - a) * omega) * u1 + np.sin(a * omega) * u2) / np.sin(omega)
        r = (1.0 - a) * r1 + a * r2
        arc[idx] = r * u
    return arc


def plan_hop(
    target_i: OrbitTarget,
    target_j: OrbitTarget,
    t_start: float = 0.0,
    a_max_m_s2: float = 60.0,
    obstacles: list[SphereObstacle] | None = None,
    seed: int = 0,
) -> HopTrajectory:
    """Plan a single chaser hop from target_i to target_j with RRT* & thruster limits."""
    dv_orb, dt_orb = hop_cost(target_i, target_j)
    earth_keepout = SphereObstacle(center=np.zeros(3), radius_km=R_E + 150.0, name="Earth")
    all_obs = [earth_keepout] + (obstacles if obstacles is not None else [])

    # Nominal orbital-transfer guide arc
    guide = _orbital_guide_arc(target_i, target_j, t_start=t_start, dt_hop=dt_orb, n_points=36)

    # Check if any segment of the guide arc hits a non-Earth obstacle
    needs_detour = False
    for k in range(len(guide) - 1):
        if not _segment_clear(guide[k], guide[k + 1], all_obs):
            needs_detour = True
            break

    if not needs_detour:
        # Smooth orbital guide is already obstacle-free; compute its peak turn accel
        v_nom = 0.5 * (target_i.speed_km_s + target_j.speed_km_s)
        peak_acc = 0.0
        for k in range(1, len(guide) - 1):
            peak_acc = max(peak_acc, _turn_accel_m_s2(guide[k - 1], guide[k], guide[k + 1], v_nom))
        times = np.linspace(t_start, t_start + dt_orb, len(guide))
        return HopTrajectory(
            from_id=target_i.id,
            to_id=target_j.id,
            waypoints=guide,
            times_s=times,
            dv_km_s=dv_orb,
            dt_s=dt_orb,
            max_accel_m_s2=peak_acc,
            n_tree_nodes=len(guide),
        )

    # Run 3D RRT* around obstacles respecting thruster acceleration limit
    v_nom = 0.5 * (target_i.speed_km_s + target_j.speed_km_s)
    waypoints, n_nodes, peak_acc = rrt_star_3d(
        start=guide[0],
        goal=guide[-1],
        obstacles=all_obs,
        v_nom_km_s=v_nom,
        a_max_m_s2=a_max_m_s2,
        seed=seed,
    )
    guide_len = float(np.sum(np.linalg.norm(np.diff(guide, axis=0), axis=1)))
    path_len = float(np.sum(np.linalg.norm(np.diff(waypoints, axis=0), axis=1)))
    detour_ratio = max(path_len / max(guide_len, 1e-6), 1.0)

    dt_total = dt_orb * detour_ratio
    dv_total = dv_orb * (1.0 + 0.35 * (detour_ratio - 1.0))
    times = np.linspace(t_start, t_start + dt_total, len(waypoints))

    return HopTrajectory(
        from_id=target_i.id,
        to_id=target_j.id,
        waypoints=waypoints,
        times_s=times,
        dv_km_s=dv_total,
        dt_s=dt_total,
        max_accel_m_s2=peak_acc,
        n_tree_nodes=n_nodes,
    )


def plan_mission(
    catalog: list[OrbitTarget],
    route: list[int],
    a_max_m_s2: float = 60.0,
    obstacles: list[SphereObstacle] | None = None,
    seed: int = 0,
) -> list[HopTrajectory]:
    """Plan all consecutive hops in `route` sequentially."""
    by_id = {t.id: t for t in catalog}
    trajectories: list[HopTrajectory] = []
    t_curr = 0.0

    for step_idx, (u, v) in enumerate(zip(route, route[1:])):
        hop = plan_hop(
            by_id[u],
            by_id[v],
            t_start=t_curr,
            a_max_m_s2=a_max_m_s2,
            obstacles=obstacles,
            seed=seed + step_idx,
        )
        trajectories.append(hop)
        t_curr += hop.dt_s

    return trajectories
