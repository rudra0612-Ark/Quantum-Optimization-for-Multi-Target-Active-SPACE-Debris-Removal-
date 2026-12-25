"""Streamlit Demo Dashboard for Multi-Target Active Space-Debris Removal.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from dashboard.state import init_session_state, run_full_pipeline
from dashboard.sidebar import render_sidebar
from dashboard import (
    tab1_orbits,
    tab2_route,
    tab3_qaoa,
    tab4_avoidance,
    tab5_mission,
    tab6_scaling,
)

st.set_page_config(
    page_title="Quantum ADR Mission Optimizer",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- HEADER ----
st.title("Quantum Optimization for Multi-Target Active Space-Debris Removal")
st.caption("Team: Rudra, Member 2, Member 3 — University Physics Project")
st.write("Joint orbital sequencing and finite-thrust trajectory planning using QUBO, QAOA, and 3D RRT*.")

# ---- STATE & SIDEBAR ----
init_session_state()
params, run_clicked = render_sidebar()

if run_clicked:
    with st.spinner("Running full mission pipeline (Orbits → QUBO → QAOA → RRT* → Avoidance)..."):
        try:
            st.session_state["mission_results"] = run_full_pipeline(params)
        except Exception as exc:
            st.error(f"Mission pipeline error: {exc}")

results = st.session_state["mission_results"]
if results.get("warning"):
    st.warning(results["warning"])

# ---- TOP METRIC CARDS ----
m1, m2, m3, m4 = st.columns(4)
m1.metric("Debris Targets (n)", f"{results['n_debris']}")
m2.metric("Best Δv", f"{results['best_dv']:.3f} km/s")
m3.metric("QAOA Found Optimum", "Yes" if results.get("qaoa_found_opt") else "No")
m4.metric("Conflicts Avoided", f"{len(results.get('avoidance_events', []))}")

# ---- TABS ----
t1, t2, t3, t4, t5, t6 = st.tabs([
    "Orbits & Costs",
    "Optimal Route",
    "QAOA vs Classical",
    "Path & Avoidance",
    "Live Mission",
    "Results & Scaling",
])

with t1:
    tab1_orbits.render(results)
with t2:
    tab2_route.render(results)
with t3:
    tab3_qaoa.render(results)
with t4:
    tab4_avoidance.render(results)
with t5:
    tab5_mission.render(results)
with t6:
    tab6_scaling.render(results)
