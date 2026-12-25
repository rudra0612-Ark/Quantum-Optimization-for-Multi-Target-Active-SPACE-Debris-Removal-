"""Tab 4: RRT* hop paths, detected dynamic hazard conflicts, and before/after re-planned paths."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.orbits import R_E, OrbitTarget
from src.planner import HopTrajectory
from src.avoidance import AvoidanceEvent, DynamicObstacle
from dashboard.tab1_orbits import _earth_surface_trace


def render(results: dict[str, object]) -> None:
    st.caption("Finite-thrust 3D RRT* hop trajectories and real-time dynamic hazard avoidance detours.")

    catalog: list[OrbitTarget] = results["catalog"]
    nom_hops: list[HopTrajectory] = results["nominal_hops"]
    av_hops: list[HopTrajectory] = results["avoidance_hops"]
    dyn_obs: list[DynamicObstacle] = results.get("dyn_obstacles", [])
    events: list[AvoidanceEvent] = results.get("avoidance_events", [])

    # Conflict table
    if events:
        st.subheader("Detected Dynamic Hazard Conflicts")
        df_ev = pd.DataFrame([
            {
                "Hop": f"{e.hop_from} → {e.hop_to}",
                "Hazard": e.obstacle_name,
                "Conflict Time (s)": round(e.conflict_time_s, 1),
                "Min Separation (km)": round(e.min_distance_km, 1),
                "Added Δv (km/s)": round(e.added_dv_km_s, 4),
                "Added Time (s)": round(e.added_dt_s, 1),
            }
            for e in events
        ])
        st.dataframe(df_ev, hide_index=True, width='stretch')
    else:
        st.success("No dynamic hazard conflicts detected along the planned hops.")

    # 3D Before vs After avoidance plot
    fig = go.Figure()
    fig.add_trace(_earth_surface_trace())

    for idx, hop in enumerate(nom_hops, start=1):
        pts = hop.waypoints
        fig.add_trace(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
            mode="lines",
            line=dict(color="#94a3b8", width=2.5, dash="dot"),
            name=f"Nominal Hop {idx} ({hop.from_id}→{hop.to_id})",
        ))

    for idx, hop in enumerate(av_hops, start=1):
        pts = hop.waypoints
        fig.add_trace(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
            mode="lines",
            line=dict(color="#00f5d4", width=4.5),
            name=f"Re-planned Hop {idx} ({hop.from_id}→{hop.to_id})",
        ))

    if dyn_obs and av_hops:
        t_all = np.linspace(float(av_hops[0].times_s[0]), float(av_hops[-1].times_s[-1]), 80)
        for obs in dyn_obs:
            op = obs.trajectory(t_all)
            fig.add_trace(go.Scatter3d(
                x=op[:, 0], y=op[:, 1], z=op[:, 2],
                mode="lines",
                line=dict(color="#ff595e", width=3, dash="dash"),
                name=f"Hazard Track: {obs.name}",
            ))

    for ev in events:
        # Mark conflict point
        obs_match = next((o for o in dyn_obs if o.name == ev.obstacle_name), None)
        if obs_match is not None:
            pt = obs_match.position_at(ev.conflict_time_s)
            fig.add_trace(go.Scatter3d(
                x=[pt[0]], y=[pt[1]], z=[pt[2]],
                mode="markers",
                marker=dict(size=9, color="#ff595e", symbol="x"),
                name=f"Conflict @ t={ev.conflict_time_s:.0f}s",
            ))

    lim = R_E + max(t.altitude_km for t in catalog) + 600.0
    fig.update_layout(
        title="Before vs. After Dynamic Avoidance Re-planning (3D ECI)",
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

    # Hop summary table
    st.subheader("Per-Hop RRT* Telemetry")
    df_hops = pd.DataFrame([
        {
            "Hop": f"{h.from_id} → {h.to_id}",
            "Δv (km/s)": round(h.dv_km_s, 4),
            "Duration (s)": round(h.dt_s, 1),
            "Waypoints": len(h.waypoints),
            "Peak Accel (m/s²)": round(h.max_accel_m_s2, 2),
            "RRT* Nodes": h.n_tree_nodes,
        }
        for h in av_hops
    ])
    st.dataframe(df_hops, hide_index=True, width='stretch')
