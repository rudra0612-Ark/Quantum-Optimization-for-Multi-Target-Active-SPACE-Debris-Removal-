# ADR sequencing QUBO

Companion code: `adr_qubo.py`. Nodes: 0 = depot (fixed start), 1..n = debris. Open path, no return.

## 0. Cost matrix (computed from the RESEARCH.md table)

Δv in km/s, symmetric:

|   | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
|0|0|.212|1.032|.153|.657|.274|
|1|.212|0|.848|.362|.458|.139|
|2|1.032|.848|0|1.177|.404|.785|
|3|.153|.362|1.177|0|.806|.398|
|4|.657|.458|.404|.806|0|.429|
|5|.274|.139|.785|.398|.429|0|

| debris used | optimal order | Δv (km/s) |
|---|---|---|
|1–3|0-3-1-2|1.363|
|1–4|0-3-1-4-2|1.376|
|1–5|0-3-1-5-4-2|1.486|

Sorting by altitude is bad (about 2.2 km/s), but **greedy nearest-Δv finds all three optima**. Include greedy as a baseline, and build extra random instances where it fails.

**Transfer times are all 2968–3050 s.** With pure Hohmann hops every route takes almost the same time, so the time weight does nearly nothing and a time limit is either always met or never met. Time only matters once Δt differs between options (phasing wait, J2 drift, path-planner duration).

## 1. Position encoding (recommended for QAOA)

y(i,t) = 1 if debris i is visited at step t. This gives x(i,j) = Σ_t y(i,t)·y(j,t+1).

Cost weights: W(i,j) = Δv(i,j)/Δv_max + λ·Δt(i,j)/Δt_max, then divided by max W.

H = Σ_i W(0,i) y(i,1) + Σ_{t=1}^{n-1} Σ_{i≠j} W(i,j) y(i,t) y(j,t+1)
  + A Σ_i (1 − Σ_t y(i,t))²   [each debris once]
  + A Σ_t (1 − Σ_i y(i,t))²   [one debris per step]

No subtours are possible, so no subtour term is needed. n² qubits.

**Q matrix.** Using y² = y, each (1 − Σ_{k∈G} y_k)² = 1 − Σ_{k∈G} y_k + 2 Σ_{k<l∈G} y_k y_l. So for each row and column group G: offset += A, Q_kk −= A, Q_kl += 2A (k<l). Then add W(0,i) to Q_kk for k=(i,1), and W(i,j) to the upper-triangle entry linking (i,t) and (j,t+1). Flat index: k = (i−1)·n + (t−1). Energy: E = yᵀQy + offset.

## 2. Arc encoding, your x(i,j)

x(i,j) = 1 for i ∈ {0..n}, j ∈ {1..n}, i≠j: n² variables.

minimise Σ W(i,j) x(i,j), subject to
- in-degree: Σ_i x(i,j) = 1 for every debris j
- depot: Σ_j x(0,j) = 1
- out-degree: Σ_j x(i,j) ≤ 1, penalty A Σ_{j<k} x(i,j) x(i,k)
- subtours (MTZ): u_i − u_j + n·x(i,j) ≤ n−1, with u_i ∈ {1..n} in binary

Equalities become A(1 − Σx)². Each MTZ row becomes A(u_i − u_j + n·x(i,j) + s_ij − (n−1))², with s_ij ∈ [0, 2n−2]. Cost is on the diagonal of Q; constraints give the off-diagonals.

For n=4, MTZ needs about 16 arcs + 8 u bits + 36 slack bits, roughly 60 qubits (fewer with out-degree as pairwise penalties). That is too large. **For n=3** only 2-cycles need penalising, A·x(i,j)·x(j,i), since the depot constraint excludes the 3-cycle: 9 qubits (`build_arc_qubo`).

## 3. Time limit and fuel budget

In the arc form, G(x) = Σ g(i,j) x(i,j) is linear. Round g and the budget to integers of resolution δ (budget S), then add

P · (Σ g x + Σ_b w_b s_b − S)²

with weights w = 1, 2, …, 2^{K−2}, S − (2^{K−1} − 1), and K = floor(log2 S) + 1. Its Q entries, with z = (x,s) and c = (g,w): Q_kk += P(c_k² − 2S c_k), Q_kl += 2P c_k c_l, offset += P S².

Example: δ = 50 m/s, 2 km/s budget gives S = 40 and 6 slack qubits per budget.

**Error trap:** in the position encoding G is already quadratic, so G² is **quartic and not a QUBO**. Also, P·S² with S = 40 is in the hundreds or thousands and buries the objective.

**Recommendation:** filter budgets after sampling (reject decoded routes that exceed them). If the budget must be in the Hamiltonian, demonstrate it once on the n=3 arc form. Unbalanced penalization is a slack-free, approximate alternative worth reading about.

## 4. Penalty weights

- Scale max W to 1 first. Use **A = 1.5** to start.
- A must make every infeasible string cost more than the best route. On this catalog the smallest sufficient A (found by exhaustive search, λ=0) is about 0.51 (n=3 full), 0.37 (n=4 full), 0.73 (n=4 reduced), 0.41 (n=5 reduced). These are instance-specific, so rerun `verify_qubo` whenever W or λ changes.
- Too large an A flattens cost differences relative to the energy range, and the optimiser then learns feasibility but not route quality. Sweep A ∈ {0.8, 1, 1.5, 2, 4} and plot P(feasible) and P(optimal).
- For budgets, P must exceed the objective gain available from a one-unit violation. Check by exhaustive search.

## 5. Ising mapping and qubits

y = (1 − Z)/2 gives H = const + Σ h_k Z_k + Σ_{k<l} J_kl Z_k Z_l, where

J_kl = Q_kl/4, h_k = −Q_kk/2 − Σ_{l≠k} Q_(kl)/4, const = offset + Σ Q_kk/2 + Σ_{k<l} Q_kl/4.

(Q_(kl) means the upper-triangle entry for the pair.) Qiskit is little-endian: variable 0 is the **rightmost** character of a count string.

| encoding | n=3 | n=4 | n=5 |
|---|---|---|---|
| position, full | 9 | 16 | 25 |
| position, reduced | 4 | 9 | **16** |
| binary index of the permutation | 3 | 5 | 7 |

**Reduced encoding:** keep y only for debris 1..n−1 at steps 1..n−1. The rest are determined: z(n,t) = 1 − Σ_i y(i,t), z(i,n) = 1 − Σ_t y(i,t), z(n,n) = S − (n−2), where S = Σ y. Constraints: at most one per row and column, plus A(S−n+2)(S−n+1). The cost stays quadratic. Use this for n=5.

The binary encoding needs a lookup over all n! routes and is not quadratic, so it amounts to brute force first. Don't use it for your main result.

An XY mixer with W-state initialisation keeps one debris per step and removes that penalty.

## 6. The novelty claim

As specified, path planning only supplies numbers to the cost matrix, which is still a two-step method. RRT* cannot sit inside a QUBO. A defensible version is **joint choice of order and trajectory option**: x(i,j,k), where k is one of K planned options (fast/expensive, phasing/cheap, detour), each with its own Δv and Δt. Degree constraints sum over k. `build_arc_qubo` accepts W of shape (N,N,K): n=3, K=2 is 18 qubits. This also gives the time–fuel trade-off real content. Check the literature before calling it new.

## 7. Test plan

1. Cost model: zero plane change reduces to Hohmann; equal altitude reduces to 2v·sin(θ/2); Δv is symmetric.
2. For n=3, 4: enumerate all bitstrings. The minimum must be feasible and equal brute force (`verify_qubo`).
3. Every feasible string: QUBO energy equals the directly summed route cost.
4. Ising energies equal QUBO energies on all strings, including the offset.
5. Repeat 2 on 100 random catalogs and several λ.
6. n=5 reduced: same checks at 16 variables.
7. Budgets: tight (no route), exactly optimal, loose.
8. QAOA: report **P(optimal) and P(feasible) from the sample distribution**, against uniform random sampling. Do not report only the best sample: with 4096 shots and 512 states, random guessing almost always contains the optimum.
9. Run several seeds, p = 1, 2, 3.

## 8. Physics points to fix before the report

- Hohmann plus one plane change also assumes the burn lies on the line where the two planes intersect. State this.
- Plane changes dominate Δv. Real multi-debris missions usually use differential J2 drift to change RAAN, which makes costs time-dependent. State it as the main limitation.
- Use RRT* or optimal control for the close approach in a relative frame (Clohessy–Wiltshire), not for the whole inter-orbit hop.
- RESEARCH.md references: verify each one. The DLR/ESA entry has no specific author or title, so don't cite it as it stands. The Hadfield line's first title is a description; cite the paper's actual title, given in parentheses there.
