"""Tab 1: Interactive 3D Plotly orbits, editable debris table, and delta-v/time heatmaps."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.orbits import R_E, OrbitTarget, propagate_circular_orbit
from src.cost_matrix import compute_cost_matrices, edge_weights

PALETTE = ["#00f5d4", "#ff595e", "#ffca3a", "#8ac926", "#c77dff", "#ff924c", "#38bdf8", "#f472b6", "#a3e635"]


def _earth_surface_trace() -> go.Surface:
    u = np.linspace(0, 2 * np.pi, 32)
    v = np.linspace(0, np.pi, 18)
    x = R_E * np.outer(np.cos(u), np.sin(v))
    y = R_E * np.outer(np.sin(u), np.sin(v))
    z = R_E * np.outer(np.ones_like(u), np.cos(v))
    return go.Surface(
        x=x, y=y, z=z,
        colorscale=[[0, "#0b2545"], [1, "#1d4ed8"]],
        showscale=False,
        opacity=0.82,
        name="Earth",
        hoverinfo="skip",
    )


def render(results: dict[str, object]) -> None:
    st.caption("Interactive 3D circular LEO/SSO orbits and pairwise Hohmann + plane-change transfer costs.")
    catalog: list[OrbitTarget] = results["catalog"]
    C: np.ndarray = results["C"]
    T: np.ndarray = results["T"]

    col_3d, col_edit = st.columns([1.35, 1.0])

    with col_3d:
        fig = go.Figure()
        fig.add_trace(_earth_surface_trace())

        for idx, target in enumerate(catalog):
            color = PALETTE[idx % len(PALETTE)]
            times = np.linspace(0.0, target.period_s, 120)
            pos, _ = propagate_circular_orbit(target, times)
            fig.add_trace(go.Scatter3d(
                x=pos[:, 0], y=pos[:, 1], z=pos[:, 2],
                mode="lines",
                line=dict(color=color, width=5 if target.id == 0 else 3, dash="dash" if target.id == 0 else "solid"),
                name=f"[{target.id}] {target.name} ({target.altitude_km:.0f} km)",
            ))
            fig.add_trace(go.Scatter3d(
                x=[pos[0, 0]], y=[pos[0, 1]], z=[pos[0, 2]],
                mode="markers+text",
                marker=dict(size=7 if target.id == 0 else 5, color=color, symbol="diamond" if target.id == 0 else "circle"),
                text=[f"{target.id}"],
                textposition="top center",
                showlegend=False,
            ))

        lim = R_E + max(t.altitude_km for t in catalog) + 500.0
        fig.update_layout(
            title="3D ECI Circular Orbits (Drag to Rotate)",
            template="plotly_dark",
            paper_bgcolor="#060913",
            height=520,
            margin=dict(l=0, r=0, t=40, b=0),
            scene=dict(
                xaxis=dict(title="ECI X (km)", range=[-lim, lim], backgroundcolor="#0b1124"),
                yaxis=dict(title="ECI Y (km)", range=[-lim, lim], backgroundcolor="#0b1124"),
                zaxis=dict(title="ECI Z (km)", range=[-lim, lim], backgroundcolor="#0b1124"),
                aspectmode="cube",
            ),
            legend=dict(font=dict(size=10)),
        )
        st.plotly_chart(fig, width='stretch')

    with col_edit:
        st.subheader("Editable Orbit Catalog")
        df_cat = pd.DataFrame([
            {
                "ID": t.id,
                "Name": t.name,
                "Altitude (km)": t.altitude_km,
                "Inc (deg)": t.inc_deg,
                "RAAN (deg)": t.raan_deg,
                "Phase (deg)": t.phase_deg,
            }
            for t in catalog
        ])
        edited_df = st.data_editor(
            df_cat,
            disabled=["ID"],
            hide_index=True,
            width='stretch',
            key="orbit_editor",
        )
        if st.button("Recompute Orbits & Costs", width='stretch'):
            new_cat = [
                OrbitTarget(
                    id=int(row["ID"]),
                    name=str(row["Name"]),
                    altitude_km=float(row["Altitude (km)"]),
                    inc_deg=float(row["Inc (deg)"]),
                    raan_deg=float(row["RAAN (deg)"]),
                    phase_deg=float(row["Phase (deg)"]),
                )
                for _, row in edited_df.iterrows()
            ]
            st.session_state["catalog"] = new_cat
            C_new, T_new = compute_cost_matrices(new_cat)
            results["catalog"] = new_cat
            results["C"] = C_new
            results["T"] = T_new
            results["W"] = edge_weights(C_new, T_new, lam=0.0)
            st.rerun()

    # Heatmaps
    h1, h2 = st.columns(2)
    labels = [f"{t.id}: {t.name[:10]}" for t in catalog]

    with h1:
        fig_dv = go.Figure(data=go.Heatmap(
            z=C, x=labels, y=labels, colorscale="Magma",
            text=np.round(C, 3), texttemplate="%{text}",
            colorbar=dict(title="Δv (km/s)"),
        ))
        fig_dv.update_layout(
            title="Pairwise Transfer Δv Matrix (km/s)",
            xaxis_title="Arrival Target",
            yaxis_title="Departure Target",
            template="plotly_dark",
            paper_bgcolor="#060913",
            height=380,
        )
        st.plotly_chart(fig_dv, width='stretch')

    with h2:
        fig_dt = go.Figure(data=go.Heatmap(
            z=T, x=labels, y=labels, colorscale="Viridis",
            text=np.round(T, 0), texttemplate="%{text}",
            colorbar=dict(title="Time (s)"),
        ))
        fig_dt.update_layout(
            title="Pairwise Transfer Time Δt Matrix (s)",
            xaxis_title="Arrival Target",
            yaxis_title="Departure Target",
            template="plotly_dark",
            paper_bgcolor="#060913",
            height=380,
        )
        st.plotly_chart(fig_dt, width='stretch')
