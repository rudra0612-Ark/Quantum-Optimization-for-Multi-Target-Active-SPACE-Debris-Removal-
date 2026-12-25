"""Main entry point for Quantum Optimization for Multi-Target Active Space-Debris Removal."""

from __future__ import annotations

import argparse

from src.orbits import get_catalog
from src.cost_matrix import compute_cost_matrices, edge_weights, format_cost_table
from src.qubo import build_position_qubo, verify_qubo
from src.baselines import (
    altitude_sort_solve,
    exact_solve,
    greedy_solve,
    simulated_annealing_qubo,
    simulated_annealing_route,
)
from src.qaoa_solver import compare_baselines_and_qaoa
from src.planner import plan_mission
from src.avoidance import apply_dynamic_avoidance, default_dynamic_obstacles
from src.visualize import animate_mission, plot_orbits


def run_stage1() -> None:
    """Stage 1: Orbit propagation, delta-v / time cost matrices, and 3D orbit plot."""
    print("=== Stage 1: Orbit Propagation & Cost Matrices ===")
    catalog = get_catalog()
    for t in catalog:
        print(
            f"  [{t.id}] {t.name:<15} | h={t.altitude_km:6.1f} km | "
            f"i={t.inc_deg:5.2f} deg | RAAN={t.raan_deg:6.2f} deg | "
            f"v_c={t.speed_km_s:.3f} km/s | T={t.period_s:.1f} s"
        )
    print()

    C, T = compute_cost_matrices(catalog)
    print(format_cost_table(C, T, catalog))
    print()

    out_path = plot_orbits(catalog, save_path="outputs/orbits_3d.png", show=False)
    print(f"Saved 3D orbit plot to: {out_path}\n")


def run_stage2() -> None:
    """Stage 2: QUBO builder verification against brute force."""
    print("=== Stage 2: QUBO Builder & Brute-Force Verification ===")
    for n_debris, reduced in [(3, False), (4, False), (4, True), (5, True)]:
        catalog = get_catalog(n_debris)
        C, T = compute_cost_matrices(catalog)
        W = edge_weights(C, T, lam=0.0)
        res = verify_qubo(W, A=1.5, reduced=reduced)
        enc = "reduced" if reduced else "full"
        print(
            f"  n={n_debris} ({enc:<7}, {res['n_qubits']:2d} qubits) | "
            f"ok={res['ok']} | QUBO={res['qubo_route']} ({res['qubo_energy']:.4f}) | "
            f"Brute={res['ref_route']} ({res['ref_cost']:.4f})"
        )
    print()


def run_stage3() -> None:
    """Stage 3: Classical baselines (exact, greedy, altitude-sort, simulated annealing)."""
    print("=== Stage 3: Classical Baselines ===")
    for n_debris in (4, 5):
        catalog = get_catalog(n_debris)
        C, T = compute_cost_matrices(catalog)
        W = edge_weights(C, T, lam=0.0)
        Q, offset, z = build_position_qubo(W, A=1.5, reduced=True)

        results = [
            exact_solve(W, C=C, T=T),
            greedy_solve(W, C=C, T=T),
            altitude_sort_solve(catalog, W, C=C, T=T),
            simulated_annealing_qubo(Q, offset, z, W, C=C, T=T, sweeps=2000, seed=7),
            simulated_annealing_route(W, C=C, T=T, sweeps=3000, seed=7),
        ]
        print(f"  Catalog n={n_debris} debris:")
        for r in results:
            dv_str = f"{r.total_dv:.3f} km/s" if r.total_dv is not None else "N/A"
            print(
                f"    {r.method:<20} | route={str(r.route):<22} | "
                f"dv={dv_str:<11} | W={r.weight_cost:.4f} | t={r.runtime_s*1000:6.2f} ms"
            )
    print()


def run_stage4() -> None:
    """Stage 4: QAOA on Qiskit simulator compared against baselines + CSV export."""
    print("=== Stage 4: QAOA Simulator vs Classical Baselines (n=4 reduced, 9 qubits) ===")
    catalog = get_catalog(4)
    csv_out = "outputs/stage4_comparison.csv"
    rows = compare_baselines_and_qaoa(
        catalog,
        lam=0.0,
        A=1.5,
        reduced=True,
        reps_list=(1, 2),
        optimizer_name="COBYLA",
        maxiter=80,
        shots=2048,
        seed=7,
        csv_path=csv_out,
    )
    print(
        f"  {'Solver':<34} | {'Qubits':>6} | {'Route':<18} | "
        f"{'dv (km/s)':>9} | {'P(feas)':>7} | {'P(opt)':>7} | {'Time(s)':>7}"
    )
    print("  " + "-" * 102)
    for r in rows:
        print(
            f"  {str(r['solver']):<34} | {str(r['n_qubits']):>6} | {str(r['route']):<18} | "
            f"{str(r['delta_v_km_s']):>9} | {str(r['p_feasible']):>7} | "
            f"{str(r['p_optimal']):>7} | {str(r['runtime_s']):>7}"
        )
    print(f"\nSaved comparison CSV to: {csv_out}\n")


def run_stage5() -> None:
    """Stage 5: RRT* path planner with thruster limits for each hop."""
    print("=== Stage 5: Hop Path Planning (RRT* with Thruster Limits) ===")
    catalog = get_catalog(4)
    route = [0, 3, 1, 4, 2]
    hops = plan_mission(catalog, route, a_max_m_s2=80.0, seed=7)
    total_dv = sum(h.dv_km_s for h in hops)
    total_dt = sum(h.dt_s for h in hops)
    for h in hops:
        print(
            f"  Hop {h.from_id} -> {h.to_id} | dv={h.dv_km_s:.4f} km/s | "
            f"dt={h.dt_s:7.1f} s | waypoints={len(h.waypoints):2d} | "
            f"peak_accel={h.max_accel_m_s2:5.2f} m/s^2"
        )
    print(f"  Total planned mission: dv={total_dv:.4f} km/s, dt={total_dt:.1f} s\n")


def run_stage6_and_7() -> None:
    """Stages 6 & 7: Dynamic obstacle avoidance + 3D Matplotlib mission animation."""
    print("=== Stage 6: Dynamic Obstacles & Re-planning ===")
    catalog = get_catalog(4)
    route = [0, 3, 1, 4, 2]
    hops = plan_mission(catalog, route, a_max_m_s2=80.0, seed=7)
    dyn_obs = default_dynamic_obstacles(hops)

    updated_hops, events = apply_dynamic_avoidance(hops, dyn_obs, a_max_m_s2=80.0, seed=7)
    for ev in events:
        print(
            f"  Conflict on hop {ev.hop_from}->{ev.hop_to} with '{ev.obstacle_name}' "
            f"at t={ev.conflict_time_s:.1f}s (dist={ev.min_distance_km:.1f} km) | "
            f"+dv={ev.added_dv_km_s:.4f} km/s, +dt={ev.added_dt_s:.1f} s"
        )
    total_dv = sum(h.dv_km_s for h in updated_hops)
    total_dt = sum(h.dt_s for h in updated_hops)
    print(f"  Post-avoidance mission: dv={total_dv:.4f} km/s, dt={total_dt:.1f} s\n")

    print("=== Stage 7: 3D Mission Animation ===")
    gif_path = animate_mission(
        catalog,
        route,
        updated_hops,
        dyn_obstacles=dyn_obs,
        save_path="outputs/mission_animation.gif",
        fps=18,
        n_frames=90,
        show=False,
    )
    print(f"Saved 3D mission animation to: {gif_path}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ADR Quantum Optimization Project")
    parser.add_argument("--stage", type=int, default=7, help="Run up to stage (1..7)")
    args = parser.parse_args()

    if args.stage >= 1:
        run_stage1()
    if args.stage >= 2:
        run_stage2()
    if args.stage >= 3:
        run_stage3()
    if args.stage >= 4:
        run_stage4()
    if args.stage >= 5:
        run_stage5()
    if args.stage >= 6:
        run_stage6_and_7()
