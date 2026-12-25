"""Tab 6: Scaling plots (cost and runtime vs n), key findings, and CSV/PNG downloads."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.orbits import get_catalog, generate_random_catalog
from src.cost_matrix import compute_cost_matrices, edge_weights
from src.baselines import exact_solve, simulated_annealing_route


@st.cache_data(show_spinner=False)
def _compute_scaling_curve() -> pd.DataFrame:
    """Benchmark exact vs SA runtime and optimal delta-v for n = 3..7 debris."""
    rows = []
    for n in range(3, 8):
        cat = get_catalog(n) if n <= 5 else generate_random_catalog(n, seed=42)
        C, T = compute_cost_matrices(cat)
        W = edge_weights(C, T, lam=0.0)
        ex = exact_solve(W, C=C, T=T)
        sa = simulated_annealing_route(W, C=C, T=T, sweeps=1500, seed=7)
        rows.append({
            "n_debris": n,
            "n_qubits_reduced": (n - 1) ** 2,
            "exact_dv_km_s": ex.total_dv,
            "sa_dv_km_s": sa.total_dv,
            "exact_time_ms": ex.runtime_s * 1000.0,
            "sa_time_ms": sa.runtime_s * 1000.0,
        })
    return pd.DataFrame(rows)


def render(results: dict[str, object]) -> None:
    st.caption("Classical & quantum scaling behavior, key physics findings, and downloadable outputs.")

    df_scale = _compute_scaling_curve()

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Optimal Δv vs. Number of Debris (n)", "Classical Solver Runtime vs. n"),
    )
    fig.add_trace(
        go.Scatter(x=df_scale["n_debris"], y=df_scale["exact_dv_km_s"], mode="lines+markers",
                   name="Exact Δv (km/s)", line=dict(color="#00f5d4", width=3)),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df_scale["n_debris"], y=df_scale["sa_dv_km_s"], mode="lines+markers",
                   name="SA Route Δv (km/s)", line=dict(color="#ffca3a", width=2, dash="dash")),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=df_scale["n_debris"], y=df_scale["exact_time_ms"], mode="lines+markers",
                   name="Exact Time (ms)", line=dict(color="#ff595e", width=3)),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(x=df_scale["n_debris"], y=df_scale["sa_time_ms"], mode="lines+markers",
                   name="SA Time (ms)", line=dict(color="#38bdf8", width=2.5)),
        row=1, col=2,
    )

    fig.update_xaxes(title_text="Number of Debris (n)", row=1, col=1)
    fig.update_xaxes(title_text="Number of Debris (n)", row=1, col=2)
    fig.update_yaxes(title_text="Total Δv (km/s)", row=1, col=1)
    fig.update_yaxes(title_text="Runtime (ms)", row=1, col=2)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#060913",
        height=400,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    st.plotly_chart(fig, width='stretch')

    st.info(
        "**Key Findings & Honest Limitations:** "
        "1) Plane-change Δv dominates LEO/SSO transfers, making naive altitude sorting ~50% more expensive than QUBO/exact optima. "
        "2) Reduced position encoding cuts qubits from n² to (n−1)², enabling 9-qubit (n=4) and 16-qubit (n=5) QAOA runs on a laptop simulator. "
        "3) Limitations: circular Keplerian orbits neglect J₂ nodal precession (which makes real RAAN costs time-dependent), and gate-based QAOA simulators hit a ~20–25 qubit memory ceiling above n=5."
    )

    # Downloads
    d1, d2, _ = st.columns([1.2, 1.2, 2.0])
    csv_path = Path("outputs/stage4_comparison.csv")
    if csv_path.exists():
        d1.download_button(
            "Download Comparison CSV",
            data=csv_path.read_bytes(),
            file_name="stage4_comparison.csv",
            mime="text/csv",
            width='stretch',
        )
    png_path = Path("outputs/orbits_3d.png")
    if png_path.exists():
        d2.download_button(
            "Download Orbit Plot PNG",
            data=png_path.read_bytes(),
            file_name="orbits_3d.png",
            mime="image/png",
            width='stretch',
        )
