"""Pytest suite for Stage 1: Orbit propagation and delta-v / time cost matrix."""

from __future__ import annotations

import numpy as np
import pytest

from src.orbits import (
    MU,
    R_E,
    OrbitTarget,
    get_catalog,
    propagate_circular_orbit,
)
from src.cost_matrix import (
    compute_cost_matrices,
    edge_weights,
    hop_cost,
)
from src.visualize import plot_orbits


def test_circular_orbit_invariants():
    """Radius, speed, orthogonality (r . v = 0), and periodicity must hold."""
    target = get_catalog()[0]
    times = np.linspace(0.0, target.period_s, 100)
    pos, vel = propagate_circular_orbit(target, times)

    radii = np.linalg.norm(pos, axis=1)
    speeds = np.linalg.norm(vel, axis=1)
    dots = np.einsum("ij,ij->i", pos, vel)

    assert np.allclose(radii, target.radius_km, rtol=1e-10)
    assert np.allclose(speeds, target.speed_km_s, rtol=1e-10)
    assert np.allclose(dots, 0.0, atol=1e-8)
    # Full-period periodicity
    assert np.allclose(pos[0], pos[-1], atol=1e-6)
    assert np.allclose(vel[0], vel[-1], atol=1e-8)


def test_zero_plane_change_reduces_to_hohmann():
    """With identical inclination and RAAN, hop_cost must equal pure Hohmann transfer."""
    a = OrbitTarget(0, "Low", 700.0, 98.5, 120.0)
    b = OrbitTarget(1, "High", 850.0, 98.5, 120.0)
    dv, dt = hop_cost(a, b)

    ri, rj = R_E + 700.0, R_E + 850.0
    at = 0.5 * (ri + rj)
    vci, vcj = np.sqrt(MU / ri), np.sqrt(MU / rj)
    vti, vtj = np.sqrt(MU * (2.0 / ri - 1.0 / at)), np.sqrt(MU * (2.0 / rj - 1.0 / at))
    expected_dv = abs(vti - vci) + abs(vcj - vtj)
    expected_dt = np.pi * np.sqrt(at ** 3 / MU)

    assert np.isclose(dv, expected_dv, rtol=1e-10)
    assert np.isclose(dt, expected_dt, rtol=1e-10)


def test_equal_altitude_reduces_to_pure_plane_change():
    """At equal altitude, dv = 2 * v_c * sin(theta / 2)."""
    a = OrbitTarget(0, "A", 780.0, 98.5, 120.0)
    b = OrbitTarget(1, "B", 780.0, 98.5, 125.0)
    dv, _ = hop_cost(a, b)

    i = np.radians(98.5)
    d_omega = np.radians(5.0)
    cos_theta = np.cos(i) ** 2 + (np.sin(i) ** 2) * np.cos(d_omega)
    theta = np.arccos(np.clip(cos_theta, -1.0, 1.0))
    vc = np.sqrt(MU / (R_E + 780.0))
    expected_dv = 2.0 * vc * np.sin(theta / 2.0)

    assert np.isclose(dv, expected_dv, rtol=1e-10)


def test_cost_symmetry_and_catalog_values():
    """Cost matrix must be symmetric, zero on diagonal, and match ADR_QUBO.md."""
    catalog = get_catalog()
    C, T = compute_cost_matrices(catalog)

    assert C.shape == (6, 6)
    assert T.shape == (6, 6)
    assert np.allclose(np.diag(C), 0.0)
    assert np.allclose(np.diag(T), 0.0)
    assert np.allclose(C, C.T, atol=1e-12)
    assert np.allclose(T, T.T, atol=1e-12)

    # Check against ADR_QUBO.md reference values (rounded to 3 decimals)
    expected_row0 = [0.0, 0.212, 1.032, 0.153, 0.657, 0.274]
    assert np.allclose(np.round(C[0], 3), expected_row0)

    # Off-diagonal transfer times are in 2968-3050 s range
    off_diag_T = T[~np.eye(6, dtype=bool)]
    assert (off_diag_T > 2960.0).all() and (off_diag_T < 3060.0).all()


def test_edge_weights_normalization():
    """edge_weights must have zero diagonal and max value 1.0."""
    catalog = get_catalog()
    C, T = compute_cost_matrices(catalog)
    W = edge_weights(C, T, lam=0.2)

    assert np.allclose(np.diag(W), 0.0)
    assert np.isclose(W.max(), 1.0)


def test_plot_orbits_creates_png(tmp_path):
    """plot_orbits should render and save a non-empty PNG file."""
    catalog = get_catalog()
    out_file = tmp_path / "orbits_test.png"
    saved = plot_orbits(catalog, save_path=out_file, show=False)
    assert saved.exists()
    assert saved.stat().st_size > 10_000
