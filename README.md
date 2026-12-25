# Quantum Optimization for Multi-Target Active Space-Debris Removal

University Physics Project — End-to-end pipeline combining orbital mechanics, QUBO/Ising optimization, QAOA simulation (`qiskit` + `qiskit-optimization`), classical baselines, finite-thrust 3D RRT* path planning, dynamic obstacle avoidance, and 3D Matplotlib animation.

## Project Structure
- `src/orbits.py` — Circular Keplerian LEO/SSO orbit propagation in ECI coordinates (`OrbitTarget`, `DEFAULT_CATALOG`).
- `src/cost_matrix.py` — Hohmann transfer + combined plane-change $\Delta v$ and transfer-time $\Delta t$ cost matrices.
- `src/qubo.py` — Position-based QUBO (full $n^2$ and reduced $(n-1)^2$), arc-based QUBO with $K$ trajectory options and linear budget slacks, and Ising mapping.
- `src/baselines.py` — Exact brute-force search, greedy nearest-neighbor, naive altitude sort, QUBO-level Simulated Annealing, and route-level Simulated Annealing.
- `src/qaoa_solver.py` — Qiskit `StatevectorSampler` QAOA solver with tunable $p$, optimizer, shots, sample distribution analysis, and CSV comparison.
- `src/planner.py` — 3D RRT* hop path planner with thruster acceleration limits ($a_{\max}$).
- `src/avoidance.py` — Moving orbital hazard detection and RRT* re-planning.
- `src/visualize.py` — Dark-space 3D orbit dashboard (`outputs/orbits_3d.png`) and 3D mission animation (`outputs/mission_animation.gif`).
- `tests/` — `pytest` suites covering Stages 1–7.
- `main.py` — Unified CLI runner (`python main.py --stage 7`).

## Quick Start
```bash
# Run all tests
python -m pytest -p no:faulthandler -v

# Run full pipeline (Stages 1-7)
python main.py --stage 7
```

## Run the Dashboard
- **Windows:** Double-click `run_dashboard.bat` (or run `python -m streamlit run app.py`).
- **macOS / Linux:** Run `chmod +x run_dashboard.sh && ./run_dashboard.sh`.
- **URL:** Open `http://localhost:8501` in your browser.
- **Stop the server:** Press `Ctrl+C` in the terminal, or on Windows run `stop_dashboard.bat` (macOS/Linux: `pkill -f "streamlit run app.py"`).

### Troubleshooting
- **Port 8501 already in use:** Run `stop_dashboard.bat` (Windows) or pass `--server.port 8502`.
- **Module not found (`streamlit`, `plotly`, `qiskit_optimization`):** Run `pip install -r requirements.txt` using the same Python interpreter that launches `streamlit`.
- **Slow QAOA simulator:** Keep $n \le 4$ (9 reduced qubits) and `shots <= 1024` or `p = 1..2` for fast live runs; the dashboard automatically loads saved outputs (`outputs/stage4_comparison.csv`, `outputs/mission_animation.gif`) if a live run is skipped or fails.

## Key Physics & QUBO Assumptions
1. **Circular Keplerian Orbits ($e = 0$):** Two-body propagation neglecting $J_2$ nodal precession and atmospheric drag over the short mission window.
2. **Combined Plane Change:** Plane rotation $\theta_{ij}$ is applied simultaneously with circularization at the higher (slower) orbit along the line of nodes.
3. **Qubit Scaling:** Reduced position encoding uses $(n-1)^2$ qubits (9 qubits for $n=4$, 16 qubits for $n=5$), fitting comfortably on a laptop statevector simulator.
4. **Joint Ordering & Trajectory Novelty:** `build_arc_qubo` supports $x(i, j, k)$ over $K$ trajectory options per hop.
