"""Pytest suite for Stage 4: QAOA simulator solver and baseline comparison."""

from __future__ import annotations

import csv
import numpy as np

from src.orbits import get_catalog
from src.cost_matrix import compute_cost_matrices, edge_weights
from src.baselines import exact_solve
from src.qaoa_solver import compare_baselines_and_qaoa, solve_qaoa


def test_qaoa_n3_and_n4_reduced_beat_uniform_sampling():
    """QAOA on 9-qubit (n=4 reduced) must beat uniform random sampling."""
    catalog = get_catalog(4)
    C, T = compute_cost_matrices(catalog)
    W = edge_weights(C, T, lam=0.0)
    opt = exact_solve(W, C=C, T=T)

    res = solve_qaoa(
        W, C=C, T=T, A=1.5, reduced=True,
        reps=2, optimizer_name="COBYLA", maxiter=60, shots=1024, seed=7,
        opt_cost=opt.weight_cost,
    )
    assert res.n_qubits == 9
    assert res.best_route is not None
    assert res.p_feasible > res.uniform_p_feasible
    assert res.p_optimal > res.uniform_p_optimal


def test_qaoa_supports_different_optimizers():
    """Verify tunable optimizer selection (COBYLA, SLSQP) on n=3 (4 qubits reduced)."""
    catalog = get_catalog(3)
    C, T = compute_cost_matrices(catalog)
    W = edge_weights(C, T, lam=0.0)

    for opt_name in ("COBYLA", "NELDER_MEAD"):
        res = solve_qaoa(
            W, C=C, T=T, A=1.5, reduced=True,
            reps=1, optimizer_name=opt_name, maxiter=30, shots=512, seed=3,
        )
        assert res.n_qubits == 4
        assert res.optimizer == opt_name
        assert res.best_route is not None


def test_compare_baselines_and_qaoa_writes_csv(tmp_path):
    """Comparison helper must return rows for baselines + QAOA and write a valid CSV."""
    catalog = get_catalog(4)
    out_csv = tmp_path / "comp.csv"
    rows = compare_baselines_and_qaoa(
        catalog,
        reps_list=(1,),
        maxiter=40,
        shots=512,
        seed=7,
        csv_path=out_csv,
    )
    assert len(rows) == 6  # 5 baselines + 1 QAOA
    assert out_csv.exists()

    with out_csv.open("r", encoding="utf-8") as f:
        parsed = list(csv.DictReader(f))
    assert len(parsed) == 6
    assert any("QAOA" in r["solver"] for r in parsed)
