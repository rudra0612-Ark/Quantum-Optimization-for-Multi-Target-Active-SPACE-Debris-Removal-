"""Tab 3: QAOA vs Classical comparison table, bar chart, bitstring histogram, and optimizer curve."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.state import MAX_SIM_QUBITS


def render(results: dict[str, object]) -> None:
    st.caption("Benchmarking Qiskit QAOA against exact search, greedy, altitude sort, and simulated annealing.")

    n_qubits = int(results["n_qubits"])
    if n_qubits > MAX_SIM_QUBITS:
        st.warning(
            f"QAOA simulator blocked: n={results['n_debris']} requires {n_qubits} reduced qubits "
            f"(exceeds the {MAX_SIM_QUBITS}-qubit laptop simulator limit). Showing classical baselines only."
        )

    # Build comparison table
    baselines = results.get("baselines", [])
    opt_ref = results.get("unconstrained_opt")
    opt_dv = opt_ref.total_dv if (opt_ref and opt_ref.total_dv) else None

    rows: list[dict[str, object]] = []
    for b in baselines:
        approx_ratio = (b.total_dv / opt_dv) if (b.total_dv is not None and opt_dv) else None
        rows.append({
            "Solver": b.method,
            "Route": str(b.route),
            "Δv (km/s)": round(b.total_dv, 4) if b.total_dv is not None else None,
            "Feasible?": "Yes" if b.route is not None else "No",
            "Runtime (s)": round(b.runtime_s, 4),
            "Approx Ratio": round(approx_ratio, 4) if approx_ratio is not None else None,
        })

    qaoa_res = results.get("qaoa_result")
    if qaoa_res is not None:
        q_dv = qaoa_res.get("best_dv")
        q_ratio = (q_dv / opt_dv) if (q_dv is not None and opt_dv) else None
        rows.append({
            "Solver": f"QAOA (p={qaoa_res['reps']}, {qaoa_res['optimizer']}, {qaoa_res['shots']} shots)",
            "Route": str(qaoa_res.get("best_route")),
            "Δv (km/s)": round(q_dv, 4) if q_dv is not None else None,
            "Feasible?": "Yes" if qaoa_res.get("best_route") is not None else "No",
            "Runtime (s)": round(float(qaoa_res["runtime_s"]), 4),
            "Approx Ratio": round(q_ratio, 4) if q_ratio is not None else None,
        })
    elif results.get("is_fallback") and results.get("fallback_csv_rows"):
        # Append precomputed QAOA rows from saved CSV when in fallback mode
        for r in results["fallback_csv_rows"]:
            if "QAOA" in r.get("solver", ""):
                dv_val = float(r["delta_v_km_s"]) if r.get("delta_v_km_s") else None
                ratio_val = (dv_val / opt_dv) if (dv_val is not None and opt_dv) else None
                rows.append({
                    "Solver": f"{r['solver']} [saved]",
                    "Route": r["route"],
                    "Δv (km/s)": round(dv_val, 4) if dv_val is not None else None,
                    "Feasible?": "Yes" if r["route"] != "None" else "No",
                    "Runtime (s)": round(float(r["runtime_s"]), 4),
                    "Approx Ratio": round(ratio_val, 4) if ratio_val is not None else None,
                })

    df = pd.DataFrame(rows)
    st.dataframe(df, hide_index=True, width='stretch')

    # Bar chart of delta-v by solver
    df_valid = df.dropna(subset=["Δv (km/s)"])
    if not df_valid.empty:
        fig_bar = go.Figure(data=go.Bar(
            x=df_valid["Solver"],
            y=df_valid["Δv (km/s)"],
            marker_color=["#00f5d4" if "QAOA" in s else "#38bdf8" for s in df_valid["Solver"]],
            text=df_valid["Δv (km/s)"],
            textposition="outside",
        ))
        fig_bar.update_layout(
            title="Total Δv Comparison Across Solvers (Lower is Better)",
            xaxis_title="Solver",
            yaxis_title="Total Δv (km/s)",
            template="plotly_dark",
            paper_bgcolor="#060913",
            height=360,
        )
        st.plotly_chart(fig_bar, width='stretch')

    # QAOA bitstring histogram + optimizer cost curve
    col_hist, col_opt = st.columns(2)
    sample_rows = results.get("qaoa_samples", [])
    cost_hist = results.get("qaoa_cost_history", [])

    with col_hist:
        if sample_rows:
            colors = [
                "#00f5d4" if r["optimal"] else ("#38bdf8" if r["feasible"] else "#475569")
                for r in sample_rows
            ]
            fig_h = go.Figure(data=go.Bar(
                x=[r["bitstring"] for r in sample_rows],
                y=[r["probability"] for r in sample_rows],
                marker_color=colors,
                hovertext=[f"Route: {r['route']}" for r in sample_rows],
            ))
            fig_h.update_layout(
                title="QAOA Top-16 Bitstring Probabilities (Cyan = Optimal Tour)",
                xaxis_title="Bitstring",
                yaxis_title="Sampling Probability",
                template="plotly_dark",
                paper_bgcolor="#060913",
                height=360,
            )
            st.plotly_chart(fig_h, width='stretch')
        else:
            st.info("Click **Run Full Mission** in the sidebar to inspect live QAOA bitstring probabilities.")

    with col_opt:
        if cost_hist:
            fig_c = go.Figure(data=go.Scatter(
                x=list(range(1, len(cost_hist) + 1)),
                y=cost_hist,
                mode="lines+markers",
                line=dict(color="#ffca3a", width=2.5),
                marker=dict(size=5),
            ))
            fig_c.update_layout(
                title="QAOA Classical Optimizer Convergence",
                xaxis_title="Optimizer Evaluation",
                yaxis_title="Expectation Value ⟨H_C⟩",
                template="plotly_dark",
                paper_bgcolor="#060913",
                height=360,
            )
            st.plotly_chart(fig_c, width='stretch')
        else:
            st.info("Click **Run Full Mission** in the sidebar to view the QAOA optimizer cost curve.")
