"""Pytest suite for Stage 3: Classical baselines (exact, greedy, SA)."""

from __future__ import annotations

import numpy as np
import pytest

from src.orbits import get_catalog, generate_random_catalog
from src.cost_matrix import compute_cost_matrices, edge_weights
from src.qubo import build_position_qubo
from src.baselines import (
    altitude_sort_solve,
    exact_solve,
    greedy_solve,
    simulated_annealing_qubo,
    simulated_annealing_route,
)


@pytest.mark.parametrize(
    "n_debris,expected_route,expected_dv",
    [
        (3, [0, 3, 1, 2], 1.363),
        (4, [0, 3, 1, 4, 2], 1.376),
        (5, [0, 3, 1, 5, 4, 2], 1.486),
    ],
)
def test_exact_solve_matches_adr_qubo_optima(
    n_debris: int, expected_route: list[int], expected_dv: float
):
    """Exact search must reproduce the known optimal routes and delta-v in ADR_QUBO.md."""
    catalog = get_catalog(n_debris)
    C, T = compute_cost_matrices(catalog)
    W = edge_weights(C, T, lam=0.0)

    res = exact_solve(W, C=C, T=T)
    assert res.route == expected_route
    assert res.total_dv is not None
    assert np.isclose(res.total_dv, expected_dv, atol=0.002)


def test_exact_solve_with_budgets():
    """Tight delta-v budget rejects all routes; sufficient budget finds optimum."""
    catalog = get_catalog(4)
    C, T = compute_cost_matrices(catalog)
    W = edge_weights(C, T, lam=0.0)

    tight = exact_solve(W, C=C, T=T, dv_budget=1.20)
    assert tight.route is None

    feasible = exact_solve(W, C=C, T=T, dv_budget=1.40)
    assert feasible.route == [0, 3, 1, 4, 2]


def test_altitude_sort_is_suboptimal():
    """Naive altitude sorting must be significantly worse than exact optimum."""
    catalog = get_catalog(5)
    C, T = compute_cost_matrices(catalog)
    W = edge_weights(C, T, lam=0.0)

    opt = exact_solve(W, C=C, T=T)
    alt = altitude_sort_solve(catalog, W, C=C, T=T)
    assert alt.total_dv is not None and opt.total_dv is not None
    assert alt.total_dv > opt.total_dv + 0.5


def test_simulated_annealing_qubo_finds_optimum_n4():
    """QUBO-level Simulated Annealing should find the exact optimum on n=4."""
    catalog = get_catalog(4)
    C, T = compute_cost_matrices(catalog)
    W = edge_weights(C, T, lam=0.0)
    Q, offset, z = build_position_qubo(W, A=1.5, reduced=True)

    opt = exact_solve(W, C=C, T=T)
    sa = simulated_annealing_qubo(Q, offset, z, W, C=C, T=T, sweeps=2000, seed=42)
    assert sa.route == opt.route
    assert np.isclose(sa.weight_cost, opt.weight_cost, atol=1e-9)


def test_simulated_annealing_route_scales_to_n8():
    """Route-level SA should match exact search on random n=6..8 catalogs."""
    for n_debris, seed in [(6, 10), (7, 20), (8, 30)]:
        cat = generate_random_catalog(n_debris, seed=seed)
        C, T = compute_cost_matrices(cat)
        W = edge_weights(C, T, lam=0.1)

        opt = exact_solve(W, C=C, T=T)
        sa = simulated_annealing_route(W, C=C, T=T, sweeps=4000, seed=seed)
        assert sa.route is not None
        assert np.isclose(sa.weight_cost, opt.weight_cost, atol=1e-6)


def test_greedy_can_fail_where_exact_and_sa_succeed():
    """Find a random n=6 instance where greedy is suboptimal while SA matches exact."""
    found_gap = False
    for seed in range(50):
        cat = generate_random_catalog(6, seed=seed)
        C, T = compute_cost_matrices(cat)
        W = edge_weights(C, T, lam=0.0)
        opt = exact_solve(W, C=C, T=T)
        grd = greedy_solve(W, C=C, T=T)
        if grd.weight_cost > opt.weight_cost + 1e-4:
            sa = simulated_annealing_route(W, C=C, T=T, sweeps=3000, seed=seed)
            assert np.isclose(sa.weight_cost, opt.weight_cost, atol=1e-6)
            found_gap = True
            break
    assert found_gap, "Expected at least one random n=6 catalog where greedy is suboptimal."
