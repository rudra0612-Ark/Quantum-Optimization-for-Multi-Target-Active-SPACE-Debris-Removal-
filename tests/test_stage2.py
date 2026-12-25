"""Pytest suite for Stage 2: QUBO builder, Ising mapping, and brute-force checks."""

from __future__ import annotations

import itertools
import numpy as np
import pytest

from src.orbits import get_catalog, generate_random_catalog
from src.cost_matrix import compute_cost_matrices, edge_weights
from src.qubo import (
    all_energies,
    all_ising_energies,
    brute_force_route,
    build_arc_qubo,
    build_position_qubo,
    decode_arc,
    decode_position,
    route_cost,
    to_ising,
    verify_qubo,
)


@pytest.mark.parametrize(
    "n_debris,reduced",
    [(3, False), (4, False), (4, True), (5, True)],
)
def test_position_qubo_matches_brute_force(n_debris: int, reduced: bool):
    """QUBO ground state must be feasible and match brute-force cost."""
    catalog = get_catalog(n_debris)
    C, T = compute_cost_matrices(catalog)
    W = edge_weights(C, T, lam=0.1)

    res = verify_qubo(W, A=1.5, reduced=reduced)
    assert res["ok"], f"Mismatch for n={n_debris}, reduced={reduced}: {res}"


@pytest.mark.parametrize("reduced", [False, True])
def test_all_feasible_strings_match_route_cost_n4(reduced: bool):
    """Every feasible bitstring for n=4 must have QUBO energy == summed route cost."""
    catalog = get_catalog(4)
    C, T = compute_cost_matrices(catalog)
    W = edge_weights(C, T, lam=0.2)

    Q, offset, z = build_position_qubo(W, A=1.5, reduced=reduced)
    energies = all_energies(Q, offset)

    feasible_count = 0
    for idx, energy in enumerate(energies):
        bits = (idx >> np.arange(len(Q))) & 1
        route = decode_position(bits, z)
        if route is not None:
            feasible_count += 1
            assert np.isclose(energy, route_cost(route, W), atol=1e-9)

    # Exactly 4! = 24 feasible permutations
    assert feasible_count == 24


def test_ising_energies_match_qubo_energies():
    """Ising Hamiltonian energies must equal QUBO energies on all 2^N bitstrings."""
    catalog = get_catalog(4)
    C, T = compute_cost_matrices(catalog)
    W = edge_weights(C, T, lam=0.0)

    Q, offset, _ = build_position_qubo(W, A=1.5, reduced=True)  # 9 qubits
    h, J, const = to_ising(Q, offset)

    e_qubo = all_energies(Q, offset)
    e_ising = all_ising_energies(h, J, const)
    assert np.allclose(e_qubo, e_ising, atol=1e-9)


def test_random_catalogs_n4():
    """Verify QUBO against brute force across 20 random n=4 catalogs and lambdas.

    Uses A=3.0 because in the reduced encoding, derived entries z[m, t] = 1 - sum y
    can become negative when constraints are violated, requiring a slightly higher
    penalty than the default catalog's A=1.5.
    """
    for seed in range(20):
        cat = generate_random_catalog(4, seed=seed)
        C, T = compute_cost_matrices(cat)
        for lam in (0.0, 0.3):
            W = edge_weights(C, T, lam=lam)
            res = verify_qubo(W, A=3.0, reduced=True)
            assert res["ok"], f"Failed on seed={seed}, lam={lam}: {res}"


def test_arc_qubo_with_trajectory_options_and_budget():
    """Arc QUBO (n=3) supports K=2 trajectory options and linear budget slacks."""
    catalog = get_catalog(3)
    C, T = compute_cost_matrices(catalog)
    W_base = edge_weights(C, T, lam=0.0)

    # Build 2 trajectory options per hop: option 0 = nominal, option 1 = 10% cheaper
    W_2opt = np.stack([W_base, 0.9 * W_base], axis=-1)
    Q, offset, arcs = build_arc_qubo(W_2opt, A=1.5)
    assert len(Q) == 18  # 9 directed arcs * 2 options

    energies = all_energies(Q, offset)
    best_idx = int(np.argmin(energies))
    bits = (best_idx >> np.arange(len(Q))) & 1
    decoded = decode_arc(bits, arcs, n_nodes=4)
    assert decoded is not None
    route, opts = decoded
    ref_route, ref_cost = brute_force_route(W_base)
    assert route == ref_route
    assert opts == [1, 1, 1]
    assert np.isclose(energies[best_idx], 0.9 * ref_cost, atol=1e-9)

    # Test budget slack on single-option n=3 arc QUBO (9 arc vars + slack vars)
    # Optimal delta-v for n=3 is 1.363 km/s (0-3-1-2)
    Q_tight, off_tight, arcs_tight = build_arc_qubo(
        W_base, A=1.5, budget_costs=C, budget_limit=1.00, budget_resolution=0.10, budget_penalty=2.0
    )
    e_tight = all_energies(Q_tight, off_tight)
    best_tight_bits = (int(np.argmin(e_tight)) >> np.arange(len(Q_tight))) & 1
    # With budget 1.00 < 1.363, the ground state cannot satisfy both route & budget with 0 penalty
    decoded_tight = decode_arc(best_tight_bits, arcs_tight, n_nodes=4)
    if decoded_tight is not None:
        r_t, _ = decoded_tight
        assert e_tight.min() > route_cost(r_t, W_base) + 0.5

    Q_ok, off_ok, arcs_ok = build_arc_qubo(
        W_base, A=1.5, budget_costs=C, budget_limit=1.50, budget_resolution=0.10, budget_penalty=2.0
    )
    e_ok = all_energies(Q_ok, off_ok)
    best_ok_bits = (int(np.argmin(e_ok)) >> np.arange(len(Q_ok))) & 1
    decoded_ok = decode_arc(best_ok_bits, arcs_ok, n_nodes=4)
    assert decoded_ok is not None
    assert decoded_ok[0] == ref_route
    assert np.isclose(e_ok.min(), ref_cost, atol=1e-9)
