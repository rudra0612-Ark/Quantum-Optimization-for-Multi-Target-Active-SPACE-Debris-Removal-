"""QUBO formulations and Ising mappings for Active Space-Debris Removal.

Supports:
1. Position encoding (full n^2 qubits and reduced (n-1)^2 qubits) for QAOA:
   y(v, t) = 1 if debris (v+1) is visited at step t.
   Node 0 is the fixed chaser depot; open path (no return to depot).
2. Arc encoding x(i, j, k) = 1 if the chaser hops from i to j using trajectory
   option k (exact for n <= 3, with optional linear fuel/time slack budgets).
3. Ising Hamiltonian conversion: y = (1 - Z) / 2.
"""

from __future__ import annotations

import itertools
import math
import numpy as np


def route_cost(route: list[int], W: np.ndarray) -> float:
    """Compute the total edge weight along an open route [0, d1, d2, ...]."""
    return float(sum(W[a, b] for a, b in zip(route, route[1:])))


def build_position_qubo(
    W: np.ndarray,
    A: float = 1.5,
    reduced: bool = False,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Build position-based QUBO (Q upper-triangular, offset, affine map z).

    Energy function: E(y) = y @ Q @ y + offset.
    z[v, t] is an affine row [const, coeff_0, ..., coeff_{N-1}] representing
    whether debris (v+1) is visited at step t (0-indexed among debris).

    - Full encoding: N = n^2 qubits.
    - Reduced encoding: N = (n-1)^2 qubits (last debris and last step derived
      affinely, e.g., 9 qubits for n=4, 16 qubits for n=5).
    """
    n = W.shape[0] - 1
    if n < 2:
        raise ValueError("Need at least 2 debris targets.")
    m = n - 1 if reduced else n
    n_vars = m * m

    z = np.zeros((n, n, n_vars + 1), dtype=float)
    for v, t in itertools.product(range(m), range(m)):
        z[v, t, 1 + v * m + t] = 1.0

    one = np.eye(n_vars + 1)[0]
    if reduced:
        # Derive last row (debris n) and last column (step n) from row/col sums
        for t in range(m):
            z[m, t] = one - z[:m, t].sum(axis=0)
        for v in range(m):
            z[v, m] = one - z[v, :m].sum(axis=0)
        z[m, m] = z[:m, :m].sum(axis=(0, 1)) - (n - 2) * one

    M = np.zeros((n_vars + 1, n_vars + 1), dtype=float)

    def add_quad(a: np.ndarray, b: np.ndarray, weight: float) -> None:
        np.add(M, weight * np.outer(a, b), out=M)

    # Objective: depot -> first debris + consecutive debris-to-debris hops
    for v in range(n):
        add_quad(one, z[v, 0], float(W[0, v + 1]))
    for t in range(n - 1):
        for u, v in itertools.permutations(range(n), 2):
            add_quad(z[u, t], z[v, t + 1], float(W[u + 1, v + 1]))

    # Feasibility penalties
    if reduced:
        for k in range(m):
            for line in (z[:m, k], z[k, :m]):
                for a, b in itertools.combinations(range(m), 2):
                    add_quad(line[a], line[b], A)
        S = z[:m, :m].sum(axis=(0, 1))
        add_quad(S - (n - 2) * one, S - (n - 1) * one, A)
    else:
        for k in range(n):
            for line in (z[k, :], z[:, k]):
                err = one - line.sum(axis=0)
                add_quad(err, err, A)

    offset = float(M[0, 0])
    Q = np.triu(M[1:, 1:]) + np.triu(M[1:, 1:].T, 1)
    Q[np.diag_indices(n_vars)] += M[0, 1:] + M[1:, 0]
    return Q, offset, z


def _add_linear_budget_slack(
    M: np.ndarray,
    arc_coeffs: np.ndarray,
    budget: float,
    resolution: float,
    penalty: float,
) -> np.ndarray:
    """Append binary slack variables for sum(arc_coeffs * x) <= budget.

    Converts sum(g * x) + sum(w_b * s_b) = S, where g = round(arc_coeffs / res)
    and S = floor(budget / res).
    """
    S = int(math.floor(budget / resolution))
    if S < 0:
        raise ValueError("Budget must be non-negative.")
    g = np.round(arc_coeffs / resolution).astype(int)

    if S == 0:
        slack_weights = np.array([], dtype=int)
    else:
        K = int(math.floor(math.log2(S))) + 1
        w = [1 << b for b in range(K - 1)]
        w.append(S - ((1 << (K - 1)) - 1))
        slack_weights = np.array(w, dtype=int)

    n_existing = M.shape[0] - 1
    n_slack = len(slack_weights)
    new_size = M.shape[0] + n_slack
    M_ext = np.zeros((new_size, new_size), dtype=float)
    M_ext[: M.shape[0], : M.shape[0]] = M

    # Build affine vector: (sum g_i x_i + sum w_b s_b - S)
    expr = np.zeros(new_size, dtype=float)
    expr[0] = -float(S)
    expr[1 : 1 + len(g)] = g.astype(float)
    if n_slack > 0:
        expr[1 + n_existing :] = slack_weights.astype(float)

    M_ext += penalty * np.outer(expr, expr)
    return M_ext


def build_arc_qubo(
    W: np.ndarray,
    A: float = 1.5,
    budget_costs: np.ndarray | None = None,
    budget_limit: float | None = None,
    budget_resolution: float = 0.05,
    budget_penalty: float = 1.5,
) -> tuple[np.ndarray, float, list[tuple[int, int, int]]]:
    """Build arc-based QUBO x(i, j, k) for n <= 3 debris (exact without MTZ).

    Supports W of shape (N, N) or (N, N, K) where K is the number of trajectory
    options per hop (joint ordering + trajectory selection).
    """
    W_3d = W[..., None] if W.ndim == 2 else W
    n_nodes, _, n_opts = W_3d.shape
    if n_nodes > 4:
        raise ValueError("Arc QUBO without MTZ subtour cuts is exact for n <= 3 debris only.")

    arcs = [
        (i, j, k)
        for i in range(n_nodes)
        for j in range(1, n_nodes)
        if i != j
        for k in range(n_opts)
    ]
    n_vars = len(arcs)
    M = np.zeros((n_vars + 1, n_vars + 1), dtype=float)
    one = np.eye(n_vars + 1)[0]

    def indicator(cond) -> np.ndarray:
        return np.r_[0.0, [1.0 if cond(i, j) else 0.0 for i, j, _ in arcs]]

    # Objective on diagonal
    for p, (i, j, k) in enumerate(arcs):
        M[p + 1, p + 1] += float(W_3d[i, j, k])

    # Depot out-degree = 1 and each debris in-degree = 1 (summed over options k)
    eq_constraints = [one - indicator(lambda i, j: i == 0)] + [
        one - indicator(lambda i, j, d=d: j == d) for d in range(1, n_nodes)
    ]
    for err in eq_constraints:
        M += A * np.outer(err, err)

    # Debris out-degree <= 1
    for d in range(1, n_nodes):
        idx = [p + 1 for p, (i, _, _) in enumerate(arcs) if i == d]
        for p, q in itertools.combinations(idx, 2):
            M[p, q] += A

    # Penalize 2-cycles (a -> b -> a)
    for a, b in itertools.combinations(range(1, n_nodes), 2):
        M += A * np.outer(
            indicator(lambda i, j, a=a, b=b: (i, j) == (a, b)),
            indicator(lambda i, j, a=a, b=b: (i, j) == (b, a)),
        )

    # Optional linear budget constraint with binary slack variables
    if budget_costs is not None and budget_limit is not None:
        bc_3d = budget_costs[..., None] if budget_costs.ndim == 2 else budget_costs
        arc_coeffs = np.array([bc_3d[i, j, k] for i, j, k in arcs], dtype=float)
        M = _add_linear_budget_slack(M, arc_coeffs, budget_limit, budget_resolution, budget_penalty)

    total_vars = M.shape[0] - 1
    offset = float(M[0, 0])
    Q = np.triu(M[1:, 1:]) + np.triu(M[1:, 1:].T, 1)
    Q[np.diag_indices(total_vars)] += M[0, 1:] + M[1:, 0]
    return Q, offset, arcs


def all_energies(Q: np.ndarray, offset: float) -> np.ndarray:
    """Evaluate E(x) = x @ Q @ x + offset for every bitstring x in 0..2^N - 1."""
    n_vars = len(Q)
    if n_vars > 20:
        raise ValueError("N > 20 requires chunked enumeration to avoid high memory usage.")
    X = ((np.arange(1 << n_vars)[:, None] >> np.arange(n_vars)) & 1).astype(float)
    return np.einsum("bi,ij,bj->b", X, Q, X, optimize=True) + offset


def to_ising(Q: np.ndarray, offset: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Map QUBO x in {0, 1} to Ising Z in {+1, -1} via x = (1 - Z) / 2.

    Returns:
        (h, J, const): H = const + sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j.
    """
    U = np.triu(Q, 1)
    d = np.diag(Q)
    h = -0.5 * d - 0.25 * (U.sum(axis=0) + U.sum(axis=1))
    J = 0.25 * U
    const = float(offset + 0.5 * d.sum() + 0.25 * U.sum())
    return h, J, const


def all_ising_energies(h: np.ndarray, J: np.ndarray, const: float) -> np.ndarray:
    """Evaluate Ising Hamiltonian on all 2^N bitstrings (x_k=0 -> Z_k=+1, x_k=1 -> Z_k=-1)."""
    n_vars = len(h)
    if n_vars > 20:
        raise ValueError("N > 20 requires chunked enumeration.")
    X = ((np.arange(1 << n_vars)[:, None] >> np.arange(n_vars)) & 1).astype(float)
    Z = 1.0 - 2.0 * X
    return const + Z @ h + np.einsum("bi,ij,bj->b", Z, J, Z, optimize=True)


def decode_position(x: np.ndarray, z: np.ndarray) -> list[int] | None:
    """Decode a position-QUBO bitstring into [0, d1, d2, ...] or None if infeasible."""
    x = np.asarray(x, dtype=float)
    v = np.round(z @ np.r_[1.0, x]).astype(int)
    ok = np.isin(v, (0, 1)).all() and (v.sum(axis=0) == 1).all() and (v.sum(axis=1) == 1).all()
    if not ok:
        return None
    return [0] + [int(np.argmax(v[:, t])) + 1 for t in range(len(v))]


def decode_arc(
    x: np.ndarray,
    arcs: list[tuple[int, int, int]],
    n_nodes: int,
) -> tuple[list[int], list[int]] | None:
    """Decode an arc-QUBO bitstring into (route, option_indices) or None if infeasible."""
    chosen = [arcs[idx] for idx in range(len(arcs)) if int(round(x[idx])) == 1]
    if len(chosen) != n_nodes - 1:
        return None

    adj: dict[int, tuple[int, int]] = {}
    in_deg = {d: 0 for d in range(1, n_nodes)}
    for i, j, k in chosen:
        if i in adj or j not in in_deg:
            return None
        adj[i] = (j, k)
        in_deg[j] += 1

    if any(deg != 1 for deg in in_deg.values()):
        return None

    route = [0]
    options: list[int] = []
    curr = 0
    visited = {0}
    while curr in adj:
        nxt, opt = adj[curr]
        if nxt in visited:
            return None
        visited.add(nxt)
        route.append(nxt)
        options.append(opt)
        curr = nxt

    if len(route) != n_nodes:
        return None
    return route, options


def brute_force_route(W: np.ndarray) -> tuple[list[int], float]:
    """Exact brute-force enumeration over all (n!) open routes starting at depot 0."""
    n = W.shape[0] - 1
    best_perm = min(
        ((0,) + p for p in itertools.permutations(range(1, n + 1))),
        key=lambda r: route_cost(list(r), W),
    )
    route = list(best_perm)
    return route, route_cost(route, W)


def verify_qubo(
    W: np.ndarray,
    A: float = 1.5,
    reduced: bool = False,
) -> dict[str, object]:
    """Verify position QUBO ground state against brute-force optimal route."""
    Q, offset, z = build_position_qubo(W, A=A, reduced=reduced)
    energies = all_energies(Q, offset)
    best_idx = int(np.argmin(energies))
    best_bits = (best_idx >> np.arange(len(Q))) & 1
    qubo_route = decode_position(best_bits, z)
    ref_route, ref_cost = brute_force_route(W)

    ok = qubo_route is not None and np.isclose(energies[best_idx], ref_cost, atol=1e-9)
    return {
        "ok": bool(ok),
        "n_qubits": len(Q),
        "qubo_route": qubo_route,
        "qubo_energy": float(energies[best_idx]),
        "ref_route": ref_route,
        "ref_cost": float(ref_cost),
    }
