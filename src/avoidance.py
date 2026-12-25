"""Dynamic obstacle modeling and trajectory re-planning for Stage 6.

Models moving debris hazards (each on its own circular Keplerian orbit) and
detects space-time conflicts along planned chaser hops. When a conflict is
detected, the chaser triggers an RRT* avoidance detour respecting thruster limits.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from src.orbits import R_E, OrbitTarget, propagate_circular_orbit
from src.planner import HopTrajectory, SphereObstacle, _turn_accel_m_s2, rrt_star_3d


@dataclass(frozen=True)
class DynamicObstacle:
    """A moving orbital hazard with a spherical keep-out radius."""

    target: OrbitTarget
    safety_radius_km: float = 450.0

    @property
    def name(self) -> str:
        return self.target.name

    def position_at(self, t_s: float) -> np.ndarray:
        """ECI position (km) at mission time t_s."""
        pos, _ = propagate_circular_orbit(self.target, np.array([t_s], dtype=float))
        return pos[0]

    def trajectory(self, times_s: np.ndarray) -> np.ndarray:
        """ECI positions (N, 3) over an array of mission times."""
        pos, _ = propagate_circular_orbit(self.target, times_s)
        return pos


@dataclass
class AvoidanceEvent:
    """Record of a detected dynamic conflict and the resulting detour."""

    hop_from: int
    hop_to: int
    obstacle_name: str
    conflict_time_s: float
    min_distance_km: float
    added_dv_km_s: float
    added_dt_s: float


def default_dynamic_obstacles(
    hops: list[HopTrajectory] | None = None,
) -> list[DynamicObstacle]:
    """Create 2 rogue debris hazards; if hops are given, aim one across hop 1's corridor."""
    # Rogue A: retrograde/crossing SSO fragment
    rogue_a = OrbitTarget(
        id=90,
        name="Rogue Fragment X",
        altitude_km=775.0,
        inc_deg=98.6,
        raan_deg=120.5,
        phase_deg=210.0,
    )
    # Rogue B: cross-inclination object that intersects the chaser corridor
    rogue_b = OrbitTarget(
        id=91,
        name="Rogue Debris Y",
        altitude_km=805.0,
        inc_deg=82.0,
        raan_deg=123.0,
        phase_deg=140.0,
    )

    if hops:
        # Calibrate Rogue A's initial phase so it passes near the midpoint of hop 0
        h0 = hops[0]
        mid_idx = len(h0.waypoints) // 2
        mid_pt = h0.waypoints[mid_idx]
        t_mid = float(h0.times_s[mid_idx])

        # Solve for phase_deg that places a circular orbit near mid_pt at t_mid
        best_phase = 0.0
        best_dist = float("inf")
        for deg in np.linspace(0.0, 360.0, 72, endpoint=False):
            cand = OrbitTarget(90, "Rogue Fragment X", 760.0, 98.4, 119.5, phase_deg=float(deg))
            pos, _ = propagate_circular_orbit(cand, np.array([t_mid]))
            d = float(np.linalg.norm(pos[0] - mid_pt))
            if d < best_dist:
                best_dist = d
                best_phase = float(deg)
        rogue_a = OrbitTarget(90, "Rogue Fragment X", 760.0, 98.4, 119.5, phase_deg=best_phase)

    return [
        DynamicObstacle(target=rogue_a, safety_radius_km=420.0),
        DynamicObstacle(target=rogue_b, safety_radius_km=380.0),
    ]


def detect_conflicts(
    hop: HopTrajectory,
    dyn_obstacles: list[DynamicObstacle],
) -> list[tuple[int, DynamicObstacle, float]]:
    """Return list of (waypoint_idx, obstacle, distance_km) where separation < safety_radius."""
    conflicts: list[tuple[int, DynamicObstacle, float]] = []
    if not dyn_obstacles:
        return conflicts

    for obs in dyn_obstacles:
        obs_pos = obs.trajectory(hop.times_s)
        dists = np.linalg.norm(hop.waypoints - obs_pos, axis=1)
        min_idx = int(np.argmin(dists))
        min_dist = float(dists[min_idx])
        if min_dist < obs.safety_radius_km:
            conflicts.append((min_idx, obs, min_dist))
    return conflicts


def replan_hop_with_avoidance(
    hop: HopTrajectory,
    dyn_obstacles: list[DynamicObstacle],
    a_max_m_s2: float = 80.0,
    seed: int = 0,
) -> tuple[HopTrajectory, list[AvoidanceEvent]]:
    """Check a single hop for dynamic conflicts and re-plan with RRT* if needed."""
    conflicts = detect_conflicts(hop, dyn_obstacles)
    if not conflicts:
        return hop, []

    # Re-plan from a safe lookahead point before the earliest conflict
    earliest_idx = min(c[0] for c in conflicts)
    replan_start_idx = max(0, earliest_idx - 4)
    start_pt = hop.waypoints[replan_start_idx]
    goal_pt = hop.waypoints[-1]

    # Build static keep-out spheres around predicted obstacle positions at conflict times
    earth_keepout = SphereObstacle(center=np.zeros(3), radius_km=R_E + 150.0, name="Earth")
    static_obs: list[SphereObstacle] = [earth_keepout]
    for c_idx, obs, _ in conflicts:
        t_c = float(hop.times_s[c_idx])
        static_obs.append(
            SphereObstacle(
                center=obs.position_at(t_c),
                radius_km=obs.safety_radius_km * 1.15,
                name=obs.name,
            )
        )

    v_nom = 7.46
    detour_pts, n_nodes, _ = rrt_star_3d(
        start=start_pt,
        goal=goal_pt,
        obstacles=static_obs,
        v_nom_km_s=v_nom,
        a_max_m_s2=a_max_m_s2,
        max_iter=400,
        seed=seed,
    )

    prefix = hop.waypoints[:replan_start_idx]
    new_waypoints = np.vstack([prefix, detour_pts]) if len(prefix) > 0 else detour_pts

    old_len = float(np.sum(np.linalg.norm(np.diff(hop.waypoints, axis=0), axis=1)))
    new_len = float(np.sum(np.linalg.norm(np.diff(new_waypoints, axis=0), axis=1)))
    ratio = max(new_len / max(old_len, 1e-6), 1.0)

    new_dt = hop.dt_s * ratio
    new_dv = hop.dv_km_s * (1.0 + 0.35 * (ratio - 1.0))
    t0 = float(hop.times_s[0])
    new_times = np.linspace(t0, t0 + new_dt, len(new_waypoints))

    peak_acc = 0.0
    for k in range(1, len(new_waypoints) - 1):
        peak_acc = max(
            peak_acc,
            _turn_accel_m_s2(new_waypoints[k - 1], new_waypoints[k], new_waypoints[k + 1], v_nom),
        )

    events = [
        AvoidanceEvent(
            hop_from=hop.from_id,
            hop_to=hop.to_id,
            obstacle_name=obs.name,
            conflict_time_s=float(hop.times_s[c_idx]),
            min_distance_km=dist,
            added_dv_km_s=new_dv - hop.dv_km_s,
            added_dt_s=new_dt - hop.dt_s,
        )
        for c_idx, obs, dist in conflicts
    ]

    updated_hop = HopTrajectory(
        from_id=hop.from_id,
        to_id=hop.to_id,
        waypoints=new_waypoints,
        times_s=new_times,
        dv_km_s=new_dv,
        dt_s=new_dt,
        max_accel_m_s2=peak_acc,
        n_tree_nodes=n_nodes,
    )
    return updated_hop, events


def apply_dynamic_avoidance(
    hops: list[HopTrajectory],
    dyn_obstacles: list[DynamicObstacle],
    a_max_m_s2: float = 80.0,
    seed: int = 0,
) -> tuple[list[HopTrajectory], list[AvoidanceEvent]]:
    """Scan all mission hops for dynamic obstacles, re-plan conflicts, and keep time continuous."""
    updated_hops: list[HopTrajectory] = []
    all_events: list[AvoidanceEvent] = []
    t_shift = 0.0

    for idx, hop in enumerate(hops):
        shifted_hop = HopTrajectory(
            from_id=hop.from_id,
            to_id=hop.to_id,
            waypoints=hop.waypoints,
            times_s=hop.times_s + t_shift,
            dv_km_s=hop.dv_km_s,
            dt_s=hop.dt_s,
            max_accel_m_s2=hop.max_accel_m_s2,
            n_tree_nodes=hop.n_tree_nodes,
        )
        replanned, events = replan_hop_with_avoidance(
            shifted_hop, dyn_obstacles, a_max_m_s2=a_max_m_s2, seed=seed + idx
        )
        t_shift += replanned.dt_s - hop.dt_s
        updated_hops.append(replanned)
        all_events.extend(events)

    return updated_hops, all_events
