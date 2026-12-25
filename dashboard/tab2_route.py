"""Tab 2: QUBO optimal route visualization, qubit count, and brute-force verification badge."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.orbits import R_E, OrbitTarget
from src.planner import HopTrajectory
from dashboard.tab1_orbits import _earth_surface_trace


def render(results: dict[str, object]) -> None:
    st.caption("QUBO-encoded visit sequence verified against exact brute-force enumeration.")

    catalog: list[OrbitTarget] = results["catalog"]
    route: list[int] = results["best_route"]
    hops: list[HopTrajectory] = results["nominal_hops"]
    n_qubits: int = int(results["n_qubits"])
    qubo_verify = results.get("qubo_verify")

    # Summary metrics + verification badge
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Optimal Route", " → ".join(str(x) for x in route))
    c2.metric("Total Orbital Δv", f"{sum(h.dv_km_s for h in hops):.4f} km/s")
    c3.metric("Total Transfer Time", f"{sum(h.dt_s for h in hops):.1f} s")
    c4.metric("QUBO Qubits (Reduced)", f"{n_qubits}")

    if qubo_verify is None:
        st.warning(f"QUBO brute-force verification skipped ({n_qubits} qubits > 20-qubit cap).")
    elif qubo_verify["ok"]:
        st.success(
            f"QUBO verified vs brute force: **PASS** "
            f"(Ground state = {qubo_verify['qubo_route']}, Energy = {qubo_verify['qubo_energy']:.4f})"
        )
    else:
        st.error(
            f"QUBO verified vs brute force: **FAIL** "
            f"(QUBO = {qubo_verify['qubo_route']} vs Brute = {qubo_verify['ref_route']})"
        )

    # 3D route plot with numbered hop arrows
    fig = go.Figure()
    fig.add_trace(_earth_surface_trace())

    by_id = {t.id: t for t in catalog}
    for step_idx, hop in enumerate(hops, start=1):
        pts = hop.waypoints
        fig.add_trace(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
            mode="lines",
            line=dict(color="#00f5d4", width=5),
            name=f"Hop {step_idx}: {hop.from_id} → {hop.to_id} ({hop.dv_km_s:.3f} km/s)",
        ))
        # Direction cone at midpoint of hop
        mid = pts[len(pts) // 2]
        nxt = pts[min(len(pts) // 2 + 1, len(pts) - 1)]
        vec = nxt - mid
        norm = np.linalg.norm(vec)
        if norm > 1e-6:
            vec = vec / norm * 600.0
            fig.add_trace(go.Cone(
                x=[mid[0]], y=[mid[1]], z=[mid[2]],
                u=[vec[0]], v=[vec[1]], w=[vec[2]],
                colorscale=[[0, "#ffca3a"], [1, "#ffca3a"]],
                showscale=False,
                sizemode="absolute",
                sizeref=450,
                showlegend=False,
            ))

    # Plot visited nodes with sequence labels
    for order_idx, node_id in enumerate(route):
        if order_idx == 0:
            pt = hops[0].waypoints[0]
            lbl = f"0: Depot"
            col = "#38bdf8"
        else:
            pt = hops[order_idx - 1].waypoints[-1]
            lbl = f"#{order_idx}: {by_id[node_id].name}"
            col = "#ffca3a"
        fig.add_trace(go.Scatter3d(
            x=[pt[0]], y=[pt[1]], z=[pt[2]],
            mode="markers+text",
            marker=dict(size=8, color=col, symbol="diamond" if order_idx == 0 else "circle"),
            text=[lbl],
            textposition="top center",
            showlegend=False,
        ))

    lim = R_E + max(t.altitude_km for t in catalog) + 600.0
    fig.update_layout(
        title=f"Optimal Multi-Target Route Sequence: {' → '.join(map(str, route))}",
        template="plotly_dark",
        paper_bgcolor="#060913",
        height=540,
        margin=dict(l=0, r=0, t=42, b=0),
        scene=dict(
            xaxis=dict(title="ECI X (km)", range=[-lim, lim], backgroundcolor="#0b1124"),
            yaxis=dict(title="ECI Y (km)", range=[-lim, lim], backgroundcolor="#0b1124"),
            zaxis=dict(title="ECI Z (km)", range=[-lim, lim], backgroundcolor="#0b1124"),
            aspectmode="cube",
        ),
    )
    st.plotly_chart(fig, width='stretch')
