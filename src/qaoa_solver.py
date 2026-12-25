"""QAOA solver using Qiskit + qiskit-optimization on a local simulator.

Implements:
- QuadraticProgram construction from QUBO (Q, offset)
- Tunable QAOA (reps p, classical optimizer, shots, seed) via StatevectorSampler
- Sample distribution analysis: P(feasible), P(optimal), best & mean feasible
  cost, and comparison against uniform random sampling
- CSV and formatted-table comparison against Stage 3 classical baselines
"""

from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from src.baselines import (
    BaselineResult,
    altitude_sort_solve,
    exact_solve,
    greedy_solve,
    simulated_annealing_qubo,
    simulated_annealing_route,
)
from src.cost_matrix import compute_cost_matrices, edge_weights
from src.orbits import OrbitTarget
from src.qubo import build_position_qubo, decode_position, route_cost


@dataclass
class QAOAResult:
    """Structured result from a QAOA run including distribution metrics."""

    reps: int
    optimizer: str
    shots: int
    n_qubits: int
    best_route: list[int] | None
    best_weight_cost: float | None
    best_dv: float | None
    best_dt: float | None
    p_feasible: float
    p_optimal: float
    mean_feasible_cost: float | None
    uniform_p_feasible: float
    uniform_p_optimal: float
    runtime_s: float


def to_quadratic_program(Q: np.ndarray, offset: float):
    """Convert upper-triangular QUBO (Q, offset) into a Qiskit QuadraticProgram."""
    from qiskit_optimization import QuadraticProgram

    qp = QuadraticProgram("adr")
    for k in range(len(Q)):
        qp.binary_var(f"y{k}")
    qp.minimize(
        constant=float(offset),
        linear=np.diag(Q).copy(),
        quadratic=np.triu(Q, 1).copy(),
    )
    return qp


def _make_optimizer(name: str, maxiter: int):
    """Instantiate a Qiskit Optimization classical optimizer by name."""
    from qiskit_optimization.optimizers import COBYLA, NELDER_MEAD, SPSA, SciPyOptimizer

    key = name.strip().upper()
    if key == "COBYLA":
        return COBYLA(maxiter=maxiter)
    if key == "NELDER_MEAD":
        return NELDER_MEAD(maxiter=maxiter)
    if key == "SPSA":
        return SPSA(maxiter=maxiter)
    if key in ("SLSQP", "POWELL"):
        return SciPyOptimizer(key, options={"maxiter": maxiter})
    raise ValueError(
        f"Unsupported optimizer '{name}'. Choose COBYLA, NELDER_MEAD, SPSA, SLSQP, or POWELL."
    )


def analyse_samples(
    samples,
    z: np.ndarray,
    W: np.ndarray,
    C: np.ndarray | None = None,
    T: np.ndarray | None = None,
    opt_cost: float | None = None,
) -> dict[str, object]:
    """Compute P(feasible), P(optimal), and feasible cost statistics from QAOA samples."""
    n_debris = z.shape[0]
    n_qubits = z.shape[2] - 1

    p_feasible = 0.0
    p_optimal = 0.0
    weighted_cost_sum = 0.0
    best_route: list[int] | None = None
    best_cost = float("inf")

    for sample in samples:
        prob = float(sample.probability)
        bits = np.asarray(sample.x, dtype=int)
        route = decode_position(bits, z)
        if route is None:
            continue

        p_feasible += prob
        cost = route_cost(route, W)
        weighted_cost_sum += prob * cost

        if opt_cost is not None and np.isclose(cost, opt_cost, atol=1e-6):
            p_optimal += prob

        if cost < best_cost:
            best_cost = cost
            best_route = route

    mean_feasible = (weighted_cost_sum / p_feasible) if p_feasible > 0.0 else None
    best_dv = route_cost(best_route, C) if (best_route is not None and C is not None) else None
    best_dt = route_cost(best_route, T) if (best_route is not None and T is not None) else None

    total_states = float(1 << n_qubits)
    uniform_p_feasible = float(math.factorial(n_debris)) / total_states
    uniform_p_optimal = 1.0 / total_states

    return {
        "p_feasible": float(p_feasible),
        "p_optimal": float(p_optimal),
        "best_route": best_route,
        "best_weight_cost": float(best_cost) if best_route is not None else None,
        "best_dv": best_dv,
        "best_dt": best_dt,
        "mean_feasible_cost": mean_feasible,
        "uniform_p_feasible": uniform_p_feasible,
        "uniform_p_optimal": uniform_p_optimal,
    }


def solve_qaoa(
    W: np.ndarray,
    C: np.ndarray | None = None,
    T: np.ndarray | None = None,
    A: float = 1.5,
    reduced: bool = True,
    reps: int = 1,
    optimizer_name: str = "COBYLA",
    maxiter: int = 80,
    shots: int = 2048,
    seed: int = 7,
    opt_cost: float | None = None,
) -> QAOAResult:
    """Solve the ADR position QUBO using Qiskit QAOA on StatevectorSampler."""
    from qiskit.primitives import StatevectorSampler
    from qiskit_optimization.algorithms import MinimumEigenOptimizer
    from qiskit_optimization.minimum_eigensolvers import QAOA

    t0 = time.perf_counter()
    Q, offset, z = build_position_qubo(W, A=A, reduced=reduced)
    qp = to_quadratic_program(Q, offset)

    sampler = StatevectorSampler(default_shots=shots, seed=seed)
    optimizer = _make_optimizer(optimizer_name, maxiter=maxiter)
    qaoa = QAOA(sampler=sampler, optimizer=optimizer, reps=reps)

    meo = MinimumEigenOptimizer(qaoa)
    result = meo.solve(qp)
    elapsed = time.perf_counter() - t0

    if opt_cost is None:
        opt_cost = exact_solve(W).weight_cost

    stats = analyse_samples(result.samples, z=z, W=W, C=C, T=T, opt_cost=opt_cost)
    return QAOAResult(
        reps=reps,
        optimizer=optimizer_name.upper(),
        shots=shots,
        n_qubits=len(Q),
        best_route=stats["best_route"],
        best_weight_cost=stats["best_weight_cost"],
        best_dv=stats["best_dv"],
        best_dt=stats["best_dt"],
        p_feasible=stats["p_feasible"],
        p_optimal=stats["p_optimal"],
        mean_feasible_cost=stats["mean_feasible_cost"],
        uniform_p_feasible=stats["uniform_p_feasible"],
        uniform_p_optimal=stats["uniform_p_optimal"],
        runtime_s=elapsed,
    )


def compare_baselines_and_qaoa(
    catalog: list[OrbitTarget],
    lam: float = 0.0,
    A: float = 1.5,
    reduced: bool = True,
    reps_list: tuple[int, ...] = (1, 2),
    optimizer_name: str = "COBYLA",
    maxiter: int = 80,
    shots: int = 2048,
    seed: int = 7,
    csv_path: str | Path = "outputs/stage4_comparison.csv",
) -> list[dict[str, object]]:
    """Run baselines + QAOA (for each p in reps_list), return rows, and write CSV."""
    C, T = compute_cost_matrices(catalog)
    W = edge_weights(C, T, lam=lam)
    Q, offset, z = build_position_qubo(W, A=A, reduced=reduced)

    exact_res = exact_solve(W, C=C, T=T)
    opt_w = exact_res.weight_cost

    baseline_runs: list[BaselineResult] = [
        exact_res,
        greedy_solve(W, C=C, T=T),
        altitude_sort_solve(catalog, W, C=C, T=T),
        simulated_annealing_qubo(Q, offset, z, W, C=C, T=T, sweeps=2000, seed=seed),
        simulated_annealing_route(W, C=C, T=T, sweeps=3000, seed=seed),
    ]

    rows: list[dict[str, object]] = []
    for b in baseline_runs:
        is_opt = b.route is not None and np.isclose(b.weight_cost, opt_w, atol=1e-6)
        rows.append(
            {
                "solver": b.method,
                "n_debris": len(catalog) - 1,
                "n_qubits": len(Q) if "QUBO" in b.method else 0,
                "route": str(b.route),
                "weight_cost": round(b.weight_cost, 6),
                "delta_v_km_s": round(b.total_dv, 4) if b.total_dv is not None else "",
                "transfer_time_s": round(b.total_dt, 1) if b.total_dt is not None else "",
                "p_feasible": 1.0 if b.route is not None else 0.0,
                "p_optimal": 1.0 if is_opt else 0.0,
                "uniform_p_optimal": "",
                "runtime_s": round(b.runtime_s, 4),
            }
        )

    for p in reps_list:
        q_res = solve_qaoa(
            W, C=C, T=T, A=A, reduced=reduced,
            reps=p, optimizer_name=optimizer_name,
            maxiter=maxiter, shots=shots, seed=seed, opt_cost=opt_w,
        )
        rows.append(
            {
                "solver": f"QAOA (p={p}, {q_res.optimizer}, {shots} shots)",
                "n_debris": len(catalog) - 1,
                "n_qubits": q_res.n_qubits,
                "route": str(q_res.best_route),
                "weight_cost": round(q_res.best_weight_cost, 6) if q_res.best_weight_cost is not None else "",
                "delta_v_km_s": round(q_res.best_dv, 4) if q_res.best_dv is not None else "",
                "transfer_time_s": round(q_res.best_dt, 1) if q_res.best_dt is not None else "",
                "p_feasible": round(q_res.p_feasible, 4),
                "p_optimal": round(q_res.p_optimal, 4),
                "uniform_p_optimal": round(q_res.uniform_p_optimal, 5),
                "runtime_s": round(q_res.runtime_s, 4),
            }
        )

    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return rows
