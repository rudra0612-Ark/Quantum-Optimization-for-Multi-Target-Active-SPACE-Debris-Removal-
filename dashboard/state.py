"""Shared state, caching, and pipeline orchestration for the Streamlit dashboard.

Imports and calls the existing modules in /src without rewriting physics or
solver logic. Uses st.session_state and fallback outputs so tab switching is
instant and the demo never hangs.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
import numpy as np
import streamlit as st

from src.orbits import OrbitTarget, generate_random_catalog, get_catalog
from src.cost_matrix import compute_cost_matrices, edge_weights
from src.qubo import build_position_qubo, decode_position, route_cost, verify_qubo
from src.baselines import (
    altitude_sort_solve,
    exact_solve,
    greedy_solve,
    simulated_annealing_qubo,
    simulated_annealing_route,
)
from src.qaoa_solver import analyse_samples, to_quadratic_program, _make_optimizer
from src.planner import plan_mission
from src.avoidance import DynamicObstacle, apply_dynamic_avoidance, default_dynamic_obstacles

MAX_SIM_QUBITS = 20  # Laptop statevector simulator safety cap (~20-25 qubits)


def init_session_state() -> None:
    """Initialize session_state with default catalog and fallback outputs."""
    if "catalog" not in st.session_state:
        st.session_state["catalog"] = get_catalog(4)
    if "catalog_source" not in st.session_state:
        st.session_state["catalog_source"] = "Default LEO/SSO Catalog"
    if "mission_results" not in st.session_state:
        st.session_state["mission_results"] = load_fallback_results(st.session_state["catalog"])


@st.cache_data(show_spinner=False)
def _load_fallback_csv(csv_path: str) -> list[dict[str, str]]:
    p = Path(csv_path)
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_fallback_results(
    catalog: list[OrbitTarget],
    warning_msg: str | None = None,
) -> dict[str, object]:
    """Compute fast classical + precomputed fallback data so the app opens immediately."""
    C, T = compute_cost_matrices(catalog)
    W = edge_weights(C, T, lam=0.0)
    exact_res = exact_solve(W, C=C, T=T)
    greedy_res = greedy_solve(W, C=C, T=T)
    alt_res = altitude_sort_solve(catalog, W, C=C, T=T)
    sa_route_res = simulated_annealing_route(W, C=C, T=T, sweeps=1500, seed=7)

    n_debris = len(catalog) - 1
    n_qubits = (n_debris - 1) ** 2
    qubo_verify = verify_qubo(W, A=1.5, reduced=True) if n_qubits <= MAX_SIM_QUBITS else None

    route = exact_res.route or [0, 3, 1, 4, 2]
    hops = plan_mission(catalog, route, a_max_m_s2=80.0, seed=7)
    dyn_obs = default_dynamic_obstacles(hops)
    updated_hops, events = apply_dynamic_avoidance(hops, dyn_obs, a_max_m_s2=80.0, seed=7)

    csv_rows = _load_fallback_csv("outputs/stage4_comparison.csv")
    qaoa_opt = any(
        "QAOA" in r.get("solver", "") and r.get("route", "") == str(route)
        for r in csv_rows
    )

    return {
        "is_fallback": True,
        "warning": warning_msg,
        "catalog": catalog,
        "C": C,
        "T": T,
        "W": W,
        "n_debris": n_debris,
        "n_qubits": n_qubits,
        "qubo_verify": qubo_verify,
        "baselines": [exact_res, greedy_res, alt_res, sa_route_res],
        "unconstrained_opt": exact_res,
        "qaoa_result": None,
        "qaoa_samples": [],
        "qaoa_cost_history": [],
        "qaoa_found_opt": qaoa_opt,
        "best_route": route,
        "best_dv": float(sum(h.dv_km_s for h in updated_hops)),
        "best_dt": float(sum(h.dt_s for h in updated_hops)),
        "nominal_hops": hops,
        "avoidance_hops": updated_hops,
        "dyn_obstacles": dyn_obs,
        "avoidance_events": events,
        "fallback_csv_rows": csv_rows,
        "gif_path": "outputs/mission_animation.gif" if Path("outputs/mission_animation.gif").exists() else None,
        "error": None,
    }


def _run_qaoa_with_history(
    W: np.ndarray,
    C: np.ndarray,
    T: np.ndarray,
    A: float,
    reps: int,
    optimizer_name: str,
    shots: int,
    seed: int,
    opt_cost: float,
) -> tuple[dict[str, object], list[dict[str, object]], list[float]]:
    """Run Qiskit QAOA while recording optimizer cost history and top bitstring samples."""
    from qiskit.primitives import StatevectorSampler
    from qiskit_optimization.algorithms import MinimumEigenOptimizer
    from qiskit_optimization.minimum_eigensolvers import QAOA

    t0 = time.perf_counter()
    Q, offset, z = build_position_qubo(W, A=A, reduced=True)
    qp = to_quadratic_program(Q, offset)

    cost_history: list[float] = []

    def _callback(_eval_count, _params, mean, _meta):
        cost_history.append(float(np.real(mean)))

    sampler = StatevectorSampler(default_shots=shots, seed=seed)
    optimizer = _make_optimizer(optimizer_name, maxiter=70)
    qaoa = QAOA(sampler=sampler, optimizer=optimizer, reps=reps, callback=_callback)
    result = MinimumEigenOptimizer(qaoa).solve(qp)
    elapsed = time.perf_counter() - t0

    stats = analyse_samples(result.samples, z=z, W=W, C=C, T=T, opt_cost=opt_cost)
    stats["runtime_s"] = elapsed
    stats["n_qubits"] = len(Q)
    stats["reps"] = reps
    stats["optimizer"] = optimizer_name
    stats["shots"] = shots

    sample_rows: list[dict[str, object]] = []
    for s in sorted(result.samples, key=lambda x: float(x.probability), reverse=True)[:16]:
        bits_arr = np.asarray(s.x, dtype=int)
        bitstr = "".join(str(b) for b in bits_arr)
        decoded = decode_position(bits_arr, z)
        is_opt = decoded is not None and np.isclose(route_cost(decoded, W), opt_cost, atol=1e-6)
        sample_rows.append({
            "bitstring": bitstr,
            "probability": float(s.probability),
            "route": str(decoded) if decoded is not None else "Infeasible",
            "feasible": decoded is not None,
            "optimal": is_opt,
        })

    return stats, sample_rows, cost_history


def run_full_pipeline(params: dict[str, object]) -> dict[str, object]:
    """Execute Stages 1-6 using /src modules based on sidebar parameters."""
    n_debris = int(params["n_debris"])
    seed = int(params["seed"])
    use_random = bool(params["use_random_catalog"])
    lam = float(params["lam"])
    penalty_A = float(params["penalty_A"])
    dv_budget = float(params["dv_budget"])
    dt_budget = float(params["dt_budget"])
    reps = int(params["qaoa_p"])
    shots = int(params["qaoa_shots"])
    optimizer_name = str(params["qaoa_optimizer"])
    restarts = int(params["qaoa_restarts"])
    hazard_on = bool(params["hazard_on"])
    hazard_phase = float(params["hazard_phase_deg"])

    curr_cat: list[OrbitTarget] = st.session_state.get("catalog", get_catalog(n_debris))
    if use_random:
        catalog = generate_random_catalog(n_debris, seed=seed)
    elif len(curr_cat) - 1 == n_debris:
        catalog = curr_cat
    else:
        catalog = get_catalog(n_debris) if n_debris <= 5 else generate_random_catalog(n_debris, seed=seed)

    st.session_state["catalog"] = catalog

    try:
        # Stage 1: Cost matrices
        C, T = compute_cost_matrices(catalog)
        W = edge_weights(C, T, lam=lam)

        # Stage 2: QUBO (reduced encoding = (n-1)^2 qubits)
        n_qubits = (n_debris - 1) ** 2
        qubo_verify = None
        Q = offset = z = None
        if n_qubits <= MAX_SIM_QUBITS:
            Q, offset, z = build_position_qubo(W, A=penalty_A, reduced=True)
            qubo_verify = verify_qubo(W, A=penalty_A, reduced=True)

        # Stage 3: Classical Baselines
        exact_res = exact_solve(W, C=C, T=T, dv_budget=dv_budget, dt_budget=dt_budget)
        unconstrained_opt = exact_solve(W, C=C, T=T)
        greedy_res = greedy_solve(W, C=C, T=T)
        alt_res = altitude_sort_solve(catalog, W, C=C, T=T)
        sa_route_res = simulated_annealing_route(W, C=C, T=T, sweeps=2500, seed=seed)

        baselines = [exact_res, greedy_res, alt_res]
        if Q is not None and offset is not None and z is not None:
            sa_qubo_res = simulated_annealing_qubo(Q, offset, z, W, C=C, T=T, sweeps=1500, seed=seed)
            baselines.append(sa_qubo_res)
        baselines.append(sa_route_res)

        # Stage 4: QAOA with restarts (blocked cleanly if > MAX_SIM_QUBITS)
        qaoa_res = None
        qaoa_samples: list[dict[str, object]] = []
        qaoa_history: list[float] = []
        qaoa_found_opt = False

        if n_qubits <= MAX_SIM_QUBITS:
            best_stats = None
            for r_idx in range(restarts):
                cand_stats, cand_samples, cand_hist = _run_qaoa_with_history(
                    W, C, T, penalty_A, reps, optimizer_name, shots, seed + r_idx,
                    unconstrained_opt.weight_cost,
                )
                if best_stats is None or (
                    cand_stats["p_optimal"] > best_stats["p_optimal"]
                    or (
                        cand_stats["p_optimal"] == best_stats["p_optimal"]
                        and cand_stats["p_feasible"] > best_stats["p_feasible"]
                    )
                ):
                    best_stats = cand_stats
                    qaoa_samples = cand_samples
                    qaoa_history = cand_hist
            qaoa_res = best_stats
            if qaoa_res and qaoa_res.get("best_route") is not None and unconstrained_opt.route is not None:
                qaoa_found_opt = (qaoa_res["best_route"] == unconstrained_opt.route)

        # Stage 5 & 6: Path Planning & Dynamic Avoidance
        best_route = exact_res.route or unconstrained_opt.route or list(range(n_debris + 1))
        nominal_hops = plan_mission(catalog, best_route, a_max_m_s2=80.0, seed=seed)

        dyn_obs: list[DynamicObstacle] = []
        avoidance_hops = nominal_hops
        events = []
        if hazard_on:
            base_obs = default_dynamic_obstacles(nominal_hops)
            t0 = base_obs[0].target
            custom_t0 = OrbitTarget(
                t0.id, t0.name, t0.altitude_km, t0.inc_deg, t0.raan_deg, phase_deg=hazard_phase
            )
            dyn_obs = [DynamicObstacle(custom_t0, base_obs[0].safety_radius_km)] + base_obs[1:]
            avoidance_hops, events = apply_dynamic_avoidance(
                nominal_hops, dyn_obs, a_max_m_s2=80.0, seed=seed
            )

        return {
            "is_fallback": False,
            "warning": None,
            "catalog": catalog,
            "C": C,
            "T": T,
            "W": W,
            "n_debris": n_debris,
            "n_qubits": n_qubits,
            "qubo_verify": qubo_verify,
            "baselines": baselines,
            "unconstrained_opt": unconstrained_opt,
            "qaoa_result": qaoa_res,
            "qaoa_samples": qaoa_samples,
            "qaoa_cost_history": qaoa_history,
            "qaoa_found_opt": qaoa_found_opt,
            "best_route": best_route,
            "best_dv": float(sum(h.dv_km_s for h in avoidance_hops)),
            "best_dt": float(sum(h.dt_s for h in avoidance_hops)),
            "nominal_hops": nominal_hops,
            "avoidance_hops": avoidance_hops,
            "dyn_obstacles": dyn_obs,
            "avoidance_events": events,
            "fallback_csv_rows": _load_fallback_csv("outputs/stage4_comparison.csv"),
            "gif_path": "outputs/mission_animation.gif" if Path("outputs/mission_animation.gif").exists() else None,
            "error": None,
        }
    except Exception as exc:
        return load_fallback_results(
            catalog,
            warning_msg=f"Live run encountered an issue ({exc}); showing saved fallback results.",
        )
