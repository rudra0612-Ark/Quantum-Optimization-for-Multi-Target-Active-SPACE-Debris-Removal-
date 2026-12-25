"""Classical baseline solvers for Multi-Target Active Space-Debris Removal.

Includes:
1. Exact brute-force search (with optional delta-v and time budgets).
2. Greedy nearest-neighbor heuristic.
3. Naive altitude-sorted heuristic (demonstrates why plane changes matter).
4. Simulated Annealing on the QUBO bitstring (direct comparison with QAOA).
5. Simulated Annealing on route permutations (scales cleanly to n = 5..8+).
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
import numpy as np

from src.orbits import OrbitTarget
from src.qubo import decode_position, route_cost


@dataclass
class BaselineResult:
    """Standardized output for classical baseline solvers."""

    method: str
    route: list[int] | None
    weight_cost: float
    total_dv: float | None = None
    total_dt: float | None = None
    runtime_s: float = 0.0
    extra: dict[str, object] | None = None


def _eval_dv_dt(
    route: list[int] | None,
    C: np.ndarray | None,
    T: np.ndarray | None,
) -> tuple[float | None, float | None]:
    if route is None:
        return None, None
    dv = route_cost(route, C) if C is not None else None
    dt = route_cost(route, T) if T is not None else None
    return dv, dt


def exact_solve(
    W: np.ndarray,
    C: np.ndarray | None = None,
    T: np.ndarray | None = None,
    dv_budget: float | None = None,
    dt_budget: float | None = None,
) -> BaselineResult:
    """Exhaustive O(n!) search over all open routes starting at depot 0."""
    t0 = time.perf_counter()
    n = W.shape[0] - 1
    best_route: list[int] | None = None
    best_cost = float("inf")

    for perm in itertools.permutations(range(1, n + 1)):
        route = [0, *perm]
        if dv_budget is not None and C is not None:
            if route_cost(route, C) > dv_budget:
                continue
        if dt_budget is not None and T is not None:
            if route_cost(route, T) > dt_budget:
                continue
        cost = route_cost(route, W)
        if cost < best_cost:
            best_cost = cost
            best_route = route

    elapsed = time.perf_counter() - t0
    dv, dt = _eval_dv_dt(best_route, C, T)
    return BaselineResult(
        method="Exact (Brute Force)",
        route=best_route,
        weight_cost=float(best_cost),
        total_dv=dv,
        total_dt=dt,
        runtime_s=elapsed,
    )


def greedy_solve(
    W: np.ndarray,
    C: np.ndarray | None = None,
    T: np.ndarray | None = None,
) -> BaselineResult:
    """Greedy nearest-neighbor heuristic starting from depot 0."""
    t0 = time.perf_counter()
    n = W.shape[0] - 1
    unvisited = set(range(1, n + 1))
    route = [0]
    curr = 0

    while unvisited:
        nxt = min(unvisited, key=lambda j: W[curr, j])
        route.append(nxt)
        unvisited.remove(nxt)
        curr = nxt

    elapsed = time.perf_counter() - t0
    dv, dt = _eval_dv_dt(route, C, T)
    return BaselineResult(
        method="Greedy Nearest",
        route=route,
        weight_cost=route_cost(route, W),
        total_dv=dv,
        total_dt=dt,
        runtime_s=elapsed,
    )


def altitude_sort_solve(
    catalog: list[OrbitTarget],
    W: np.ndarray,
    C: np.ndarray | None = None,
    T: np.ndarray | None = None,
) -> BaselineResult:
    """Naive baseline: visit debris in ascending order of orbital altitude."""
    t0 = time.perf_counter()
    debris_sorted = sorted(catalog[1:], key=lambda t: t.altitude_km)
    route = [0] + [t.id for t in debris_sorted]
    elapsed = time.perf_counter() - t0
    dv, dt = _eval_dv_dt(route, C, T)
    return BaselineResult(
        method="Altitude Sort",
        route=route,
        weight_cost=route_cost(route, W),
        total_dv=dv,
        total_dt=dt,
        runtime_s=elapsed,
    )


def simulated_annealing_qubo(
    Q: np.ndarray,
    offset: float,
    z: np.ndarray,
    W: np.ndarray,
    C: np.ndarray | None = None,
    T: np.ndarray | None = None,
    sweeps: int = 2000,
    t_start: float = 5.0,
    t_end: float = 0.01,
    seed: int = 0,
) -> BaselineResult:
    """Simulated Annealing directly on QUBO bitstrings with O(N) single-bit flip updates.

    For symmetric interaction matrix S = Q + Q.T - diag(diag(Q)), flipping bit k
    from x_k to (1 - x_k) changes energy by:
        delta_E = (1 - 2*x_k) * (Q_kk + sum_{j != k} S_kj * x_j)
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_vars = len(Q)

    # Symmetrized off-diagonal + diagonal for fast delta-E lookup
    Q_off = np.triu(Q, 1) + np.triu(Q, 1).T
    diag = np.diag(Q)

    x = rng.integers(0, 2, size=n_vars, dtype=int)
    energy = float(x @ Q @ x + offset)

    best_x = x.copy()
    best_energy = energy
    best_feasible_x: np.ndarray | None = None
    best_feasible_energy = float("inf")

    if decode_position(x, z) is not None:
        best_feasible_x = x.copy()
        best_feasible_energy = energy

    temps = np.geomspace(t_start, t_end, sweeps)
    for temp in temps:
        for _ in range(n_vars):
            k = int(rng.integers(0, n_vars))
            # Exact energy change of flipping bit k
            local_field = float(diag[k] + Q_off[k] @ x)
            delta_e = (1 - 2 * int(x[k])) * local_field

            if delta_e <= 0.0 or rng.random() < np.exp(-delta_e / temp):
                x[k] = 1 - x[k]
                energy += delta_e
                if energy < best_energy:
                    best_energy = energy
                    best_x = x.copy()
                if energy < best_feasible_energy and decode_position(x, z) is not None:
                    best_feasible_energy = energy
                    best_feasible_x = x.copy()

    chosen_x = best_feasible_x if best_feasible_x is not None else best_x
    route = decode_position(chosen_x, z)
    elapsed = time.perf_counter() - t0
    dv, dt = _eval_dv_dt(route, C, T)
    w_cost = route_cost(route, W) if route is not None else float(best_energy)

    return BaselineResult(
        method="SA (QUBO)",
        route=route,
        weight_cost=w_cost,
        total_dv=dv,
        total_dt=dt,
        runtime_s=elapsed,
        extra={"qubo_energy": float(best_feasible_energy if best_feasible_x is not None else best_energy)},
    )


def simulated_annealing_route(
    W: np.ndarray,
    C: np.ndarray | None = None,
    T: np.ndarray | None = None,
    sweeps: int = 3000,
    t_start: float = 1.0,
    t_end: float = 1e-4,
    seed: int = 0,
) -> BaselineResult:
    """Simulated Annealing on route permutations using swap / 2-opt moves."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n = W.shape[0] - 1

    perm = [int(v) for v in rng.permutation(range(1, n + 1))]
    route = [0] + perm
    cost = route_cost(route, W)

    best_route = list(route)
    best_cost = cost

    temps = np.geomspace(t_start, t_end, sweeps)
    for temp in temps:
        i, j = sorted(rng.choice(range(1, n + 1), size=2, replace=False))
        cand = list(route)
        if rng.random() < 0.5:
            cand[i], cand[j] = cand[j], cand[i]  # swap
        else:
            cand[i : j + 1] = reversed(cand[i : j + 1])  # 2-opt reversal

        cand_cost = route_cost(cand, W)
        delta = cand_cost - cost
        if delta <= 0.0 or rng.random() < np.exp(-delta / temp):
            route = cand
            cost = cand_cost
            if cost < best_cost:
                best_cost = cost
                best_route = list(route)

    elapsed = time.perf_counter() - t0
    dv, dt = _eval_dv_dt(best_route, C, T)
    return BaselineResult(
        method="SA (Route)",
        route=best_route,
        weight_cost=float(best_cost),
        total_dv=dv,
        total_dt=dt,
        runtime_s=elapsed,
    )
