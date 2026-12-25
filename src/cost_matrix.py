"""Delta-v and transfer-time cost matrices for multi-target ADR.

Analytical transfer model (circular Keplerian orbits):
1. Hohmann transfer between radii r_i and r_j with semi-major axis a_t = (r_i + r_j)/2.
2. Total dihedral plane-change angle theta_ij between orbital planes (i_i, Omega_i)
   and (i_j, Omega_j):
       cos(theta_ij) = cos(i_i)*cos(i_j) + sin(i_i)*sin(i_j)*cos(Omega_j - Omega_i)
3. Combined plane change + circularization burn applied at the HIGHER (slower)
   orbit to minimize fuel cost (cheaper than two separate burns).
4. Assumes burns occur along the line of nodes (intersection of the two planes)
   and neglects phasing wait time and J2 nodal precession.
"""

from __future__ import annotations

import itertools
import numpy as np

from src.orbits import MU, R_E, OrbitTarget


def hop_cost(a: OrbitTarget, b: OrbitTarget) -> tuple[float, float]:
    """Compute (delta_v_km_s, transfer_time_s) for a Hohmann + plane-change hop.

    Args:
        a: Departure OrbitTarget.
        b: Arrival OrbitTarget.

    Returns:
        (dv, dt): Total delta-v in km/s and half-ellipse transfer time in seconds.
    """
    ri = R_E + a.altitude_km
    rj = R_E + b.altitude_km

    i1 = np.radians(a.inc_deg)
    i2 = np.radians(b.inc_deg)
    d_raan = np.radians(b.raan_deg - a.raan_deg)

    # Cosine of the dihedral angle between the two orbital planes
    cos_theta = np.cos(i1) * np.cos(i2) + np.sin(i1) * np.sin(i2) * np.cos(d_raan)
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))

    # Hohmann transfer ellipse semi-major axis and vis-viva speeds
    a_t = 0.5 * (ri + rj)
    v_ci = np.sqrt(MU / ri)
    v_cj = np.sqrt(MU / rj)
    v_ti = np.sqrt(MU * (2.0 / ri - 1.0 / a_t))
    v_tj = np.sqrt(MU * (2.0 / rj - 1.0 / a_t))

    def combined_burn(v1: float, v2: float) -> float:
        """Law of cosines for simultaneous speed change and plane rotation."""
        return float(np.sqrt(max(v1 * v1 + v2 * v2 - 2.0 * v1 * v2 * cos_theta, 0.0)))

    # Apply the plane change at the higher (slower) orbit to save fuel
    if rj >= ri:
        dv1 = abs(v_ti - v_ci)
        dv2 = combined_burn(v_tj, v_cj)
    else:
        dv1 = combined_burn(v_ci, v_ti)
        dv2 = abs(v_cj - v_tj)

    dv = float(dv1 + dv2)
    dt = float(np.pi * np.sqrt(a_t ** 3 / MU))
    return dv, dt


def compute_cost_matrices(catalog: list[OrbitTarget]) -> tuple[np.ndarray, np.ndarray]:
    """Compute (C, T) matrices of shape (N, N) for a catalog of N targets.

    C[i, j] is delta-v in km/s (0 on diagonal).
    T[i, j] is Hohmann transfer time in seconds (0 on diagonal).
    """
    n_nodes = len(catalog)
    C = np.zeros((n_nodes, n_nodes), dtype=float)
    T = np.zeros((n_nodes, n_nodes), dtype=float)

    for i, j in itertools.permutations(range(n_nodes), 2):
        C[i, j], T[i, j] = hop_cost(catalog[i], catalog[j])

    return C, T


def edge_weights(C: np.ndarray, T: np.ndarray, lam: float = 0.0) -> np.ndarray:
    """Combine normalized delta-v and normalized transfer time into QUBO weights.

    W = C / max(C) + lam * T / max(T), with diagonal zeroed and scaled so max(W) = 1.
    """
    c_max = C.max()
    t_max = T.max()
    W = (C / c_max if c_max > 0 else np.zeros_like(C))
    if lam != 0.0 and t_max > 0:
        W = W + lam * (T / t_max)
    np.fill_diagonal(W, 0.0)
    w_max = W.max()
    return W / w_max if w_max > 0 else W


def format_cost_table(
    C: np.ndarray,
    T: np.ndarray,
    catalog: list[OrbitTarget] | None = None,
) -> str:
    """Format delta-v (km/s) and transfer-time (s) matrices as readable tables."""
    n = C.shape[0]
    labels = [f"{t.id}:{t.name[:10]}" for t in catalog] if catalog else [str(i) for i in range(n)]

    def _fmt(mat: np.ndarray, title: str, fmt_str: str) -> str:
        header = f"{title}\n" + f"{'From \\ To':<14}" + "".join(f"{lbl:>12}" for lbl in labels)
        rows = [header, "-" * (14 + 12 * n)]
        for i in range(n):
            row_vals = "".join(f"{mat[i, j]:>12{fmt_str}}" for j in range(n))
            rows.append(f"{labels[i]:<14}{row_vals}")
        return "\n".join(rows)

    dv_str = _fmt(C, "Delta-v Cost Matrix (km/s):", ".3f")
    dt_str = _fmt(T, "Transfer Time Matrix (s):", ".1f")
    return f"{dv_str}\n\n{dt_str}"
