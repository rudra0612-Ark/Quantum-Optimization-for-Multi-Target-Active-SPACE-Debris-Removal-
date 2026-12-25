"""Sidebar controls for the ADR Quantum Optimization Streamlit dashboard."""

from __future__ import annotations

import streamlit as st

from src.orbits import generate_random_catalog, get_catalog
from dashboard.state import MAX_SIM_QUBITS


def render_sidebar() -> tuple[dict[str, object], bool]:
    """Render all simulation/solver inputs on the left sidebar."""
    st.sidebar.header("Mission & Solver Controls")

    n_debris = st.sidebar.slider(
        "Number of Debris (n)",
        min_value=3,
        max_value=8,
        value=4,
        step=1,
        help="QAOA simulator supports n <= 5 (<= 16 reduced qubits); n = 6..8 runs classical + RRT*.",
    )
    n_qubits = (n_debris - 1) ** 2
    if n_qubits <= MAX_SIM_QUBITS:
        st.sidebar.caption(f"Reduced QUBO size: **{n_qubits} qubits** (within {MAX_SIM_QUBITS}-qubit limit)")
    else:
        st.sidebar.warning(f"Reduced QUBO needs **{n_qubits} qubits** (> {MAX_SIM_QUBITS} cap) — QAOA blocked.")

    col_seed, col_btn = st.sidebar.columns([1.1, 1.2])
    seed = int(col_seed.number_input("Seed", min_value=0, max_value=9999, value=7, step=1))
    use_random_clicked = col_btn.button("Random Catalog", width='stretch')
    if use_random_clicked:
        st.session_state["catalog"] = generate_random_catalog(n_debris, seed=seed)
        st.session_state["catalog_source"] = f"Random (seed={seed})"
    elif len(st.session_state.get("catalog", [])) - 1 != n_debris:
        st.session_state["catalog"] = (
            get_catalog(n_debris) if n_debris <= 5 else generate_random_catalog(n_debris, seed=seed)
        )
        st.session_state["catalog_source"] = "Default" if n_debris <= 5 else f"Random (seed={seed})"

    st.sidebar.divider()
    st.sidebar.subheader("Budgets & Penalties")
    dv_budget = st.sidebar.slider("Δv Budget (km/s)", min_value=0.8, max_value=5.0, value=2.5, step=0.1)
    dt_budget = st.sidebar.slider("Time Budget (s)", min_value=6000, max_value=30000, value=20000, step=500)
    penalty_A = st.sidebar.slider("QUBO Penalty Weight (A)", min_value=0.5, max_value=4.0, value=1.5, step=0.25)
    lam = st.sidebar.slider("Time Cost Weight (λ)", min_value=0.0, max_value=1.0, value=0.0, step=0.05)

    st.sidebar.divider()
    st.sidebar.subheader("QAOA Simulator")
    qaoa_p = st.sidebar.slider("Circuit Layers (p)", min_value=1, max_value=4, value=2, step=1)
    qaoa_shots = st.sidebar.select_slider("Shots", options=[256, 512, 1024, 2048, 4096], value=1024)
    qaoa_optimizer = st.sidebar.selectbox("Optimizer", options=["COBYLA", "NELDER_MEAD", "SPSA", "SLSQP"], index=0)
    qaoa_restarts = st.sidebar.slider("Restarts", min_value=1, max_value=5, value=1, step=1)

    st.sidebar.divider()
    st.sidebar.subheader("Dynamic Hazard")
    hazard_on = st.sidebar.toggle("Enable Dynamic Debris Hazard", value=True)
    hazard_phase_deg = st.sidebar.slider(
        "Hazard Start Phase (deg)", min_value=0, max_value=355, value=180, step=5, disabled=not hazard_on
    )

    st.sidebar.divider()
    run_clicked = st.sidebar.button("Run Full Mission", type="primary", width='stretch')

    # Status line
    res = st.session_state.get("mission_results", {})
    mode_label = "Using saved results" if res.get("is_fallback", True) else "Live run"
    st.sidebar.caption(f"Status: **Server OK | {mode_label}**")

    params = {
        "n_debris": n_debris,
        "seed": seed,
        "use_random_catalog": use_random_clicked,
        "dv_budget": dv_budget,
        "dt_budget": dt_budget,
        "penalty_A": penalty_A,
        "lam": lam,
        "qaoa_p": qaoa_p,
        "qaoa_shots": qaoa_shots,
        "qaoa_optimizer": qaoa_optimizer,
        "qaoa_restarts": qaoa_restarts,
        "hazard_on": hazard_on,
        "hazard_phase_deg": hazard_phase_deg,
    }
    return params, run_clicked
