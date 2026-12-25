"""Active debris removal: order optimisation as a QUBO.
Tested: qiskit 2.6.3, qiskit-optimization 0.7.0.
Node 0 = chaser depot (fixed start), 1..n = debris, open path (no return)."""
import itertools
import numpy as np

MU, R_E = 398600.4418, 6371.0
# (altitude km, inclination deg, RAAN deg)
CATALOG = [(780, 98.5, 120.0), (845, 98.7, 121.5), (790, 98.4, 128.0),
           (715, 98.2, 119.0), (820, 99.1, 125.0), (750, 98.0, 122.0)]


def hop_cost(a, b):
    """(delta-v km/s, transfer time s): Hohmann + plane change at higher orbit."""
    ri, rj = R_E + a[0], R_E + b[0]
    i1, i2 = np.radians([a[1], b[1]])
    c = np.cos(i1)*np.cos(i2) + np.sin(i1)*np.sin(i2)*np.cos(np.radians(b[2]-a[2]))
    c = np.clip(c, -1, 1)
    at = (ri + rj) / 2
    vi, vj = np.sqrt(MU/ri), np.sqrt(MU/rj)
    ti, tj = np.sqrt(MU*(2/ri - 1/at)), np.sqrt(MU*(2/rj - 1/at))
    turn = lambda x, y: np.sqrt(max(x*x + y*y - 2*x*y*c, 0.0))
    dv = abs(ti-vi) + turn(tj, vj) if rj >= ri else turn(vi, ti) + abs(vj-tj)
    return dv, np.pi*np.sqrt(at**3/MU)


def cost_matrices(n):
    N = n + 1
    C, T = np.zeros((N, N)), np.zeros((N, N))
    for i, j in itertools.permutations(range(N), 2):
        C[i, j], T[i, j] = hop_cost(CATALOG[i], CATALOG[j])
    return C, T


def edge_weights(C, T, lam=0.0):
    """Normalised dv + lam * normalised time, scaled so the max is 1."""
    W = C/C.max() + lam*T/T.max()
    np.fill_diagonal(W, 0)
    return W/W.max()


def build_position_qubo(W, A, reduced=False):
    """Return (Q upper triangular, offset, z). E(y) = y@Q@y + offset.
    z[v, t] is an affine row [const, coeffs...]: 1 if debris v+1 is at position t.
    full: n*n qubits.  reduced: (n-1)^2 qubits (last debris/position derived)."""
    n = W.shape[0] - 1
    m = n - 1 if reduced else n
    N = m*m
    z = np.zeros((n, n, N+1))
    for v, t in itertools.product(range(m), range(m)):
        z[v, t, 1 + v*m + t] = 1
    one = np.eye(N+1)[0]
    if reduced:
        for t in range(m):
            z[m, t] = one - z[:m, t].sum(0)
        for v in range(m):
            z[v, m] = one - z[v, :m].sum(0)
        z[m, m] = z[:m, :m].sum((0, 1)) - (n-2)*one
    M = np.zeros((N+1, N+1))
    mul = lambda a, b, w: np.add(M, w*np.outer(a, b), out=M)
    for v in range(n):                       # depot -> first debris
        mul(one, z[v, 0], W[0, v+1])
    for t in range(n-1):                     # consecutive hops
        for u, v in itertools.permutations(range(n), 2):
            mul(z[u, t], z[v, t+1], W[u+1, v+1])
    if reduced:
        for k in range(m):
            for line in (z[:m, k], z[k, :m]):  # at most one per column / row
                for a, b in itertools.combinations(range(m), 2):
                    mul(line[a], line[b], A)
        S = z[:m, :m].sum((0, 1))
        mul(S - (n-2)*one, S - (n-1)*one, A)   # S in {n-2, n-1}
    else:
        for k in range(n):
            for line in (z[k, :], z[:, k]):    # exactly one per row / column
                e = one - line.sum(0)
                mul(e, e, A)
    offset = M[0, 0]
    Q = np.triu(M[1:, 1:]) + np.triu(M[1:, 1:].T, 1)
    Q[np.diag_indices(N)] += M[0, 1:] + M[1:, 0]
    return Q, offset, z


def all_energies(Q, offset):
    """Energy of every bitstring; index bit k = variable k (Qiskit order)."""
    N = len(Q)
    if N > 20:
        raise ValueError("chunk this for more than 20 variables")
    X = ((np.arange(2**N)[:, None] >> np.arange(N)) & 1).astype(float)
    return np.einsum("bi,ij,bj->b", X, Q, X, optimize=True) + offset


def decode(x, z):
    """Bitstring -> [0, debris...] or None if infeasible."""
    v = np.round(z @ np.r_[1, x]).astype(int)
    ok = np.isin(v, (0, 1)).all() and (v.sum(0) == 1).all() and (v.sum(1) == 1).all()
    return [0] + [int(np.argmax(v[:, t])) + 1 for t in range(len(v))] if ok else None


def build_arc_qubo(W, A):
    """Your x(i,j) form. Exact for n <= 3 only (longer subtours need MTZ/cuts).
    W[i,j] may be (N,N) or (N,N,K) for K trajectory options per hop."""
    W = W[..., None] if W.ndim == 2 else W
    N_nodes, _, K = W.shape
    if N_nodes > 4:
        raise ValueError("n <= 3 only")
    arcs = [(i, j, k) for i in range(N_nodes) for j in range(1, N_nodes)
            if i != j for k in range(K)]
    V = len(arcs)
    M = np.zeros((V+1, V+1))
    vec = lambda cond: np.r_[0.0, [1.0 if cond(i, j) else 0.0 for i, j, _ in arcs]]
    one = np.eye(V+1)[0]
    for p, (i, j, k) in enumerate(arcs):
        M[p+1, p+1] += W[i, j, k]
    for e in [one - vec(lambda i, j: i == 0)] + [one - vec(lambda i, j: j == d)
                                                 for d in range(1, N_nodes)]:
        M += A*np.outer(e, e)
    for d in range(1, N_nodes):                  # out-degree of a debris <= 1
        idx = [p+1 for p, a in enumerate(arcs) if a[0] == d]
        for p, q in itertools.combinations(idx, 2):
            M[p, q] += A
    for a, b in itertools.combinations(range(1, N_nodes), 2):   # 2-cycles
        M += A*np.outer(vec(lambda i, j: (i, j) == (a, b)),
                        vec(lambda i, j: (i, j) == (b, a)))
    Q = np.triu(M[1:, 1:]) + np.triu(M[1:, 1:].T, 1)
    Q[np.diag_indices(V)] += M[0, 1:] + M[1:, 0]
    return Q, M[0, 0], arcs


def brute_force(W):
    n = W.shape[0] - 1
    cost = lambda p: sum(W[a, b] for a, b in zip(p, p[1:]))
    best = min(((0,) + p for p in itertools.permutations(range(1, n+1))), key=cost)
    return list(best), cost(best)


def verify_qubo(W, A, reduced=False):
    Q, off, z = build_position_qubo(W, A, reduced)
    E = all_energies(Q, off)
    k = int(np.argmin(E))
    route = decode((k >> np.arange(len(Q))) & 1, z)
    ref, ref_cost = brute_force(W)
    ok = route is not None and np.isclose(E[k], ref_cost)
    return ok, route, float(E[k]), ref, float(ref_cost)


def to_ising(Q, offset):
    """x = (1 - Z)/2  ->  const + sum h_i Z_i + sum J_ij Z_i Z_j."""
    U = np.triu(Q, 1)
    d = np.diag(Q)
    h = -d/2 - (U.sum(0) + U.sum(1))/4
    return h, U/4, offset + d.sum()/2 + U.sum()/4


def to_quadratic_program(Q, offset):
    from qiskit_optimization import QuadraticProgram
    qp = QuadraticProgram("adr")
    for k in range(len(Q)):
        qp.binary_var(f"y{k}")
    qp.minimize(constant=float(offset), linear=np.diag(Q).copy(), quadratic=np.triu(Q, 1))
    return qp


def solve_qaoa(Q, offset, reps=1, maxiter=100, shots=4096, seed=7):
    """Returns the MinimumEigenOptimizer result (inspect result.samples)."""
    from qiskit.primitives import StatevectorSampler
    from qiskit_optimization.algorithms import MinimumEigenOptimizer
    from qiskit_optimization.minimum_eigensolvers import QAOA
    from qiskit_optimization.optimizers import COBYLA
    qaoa = QAOA(StatevectorSampler(default_shots=shots, seed=seed),
                COBYLA(maxiter=maxiter), reps=reps)
    return MinimumEigenOptimizer(qaoa).solve(to_quadratic_program(Q, offset))


# ---- TODO (Antigravity) ----------------------------------------------------
def analyse_samples(result, z, W):
    """P(feasible), P(optimal), best and mean feasible cost, from result.samples."""
    raise NotImplementedError


def simulated_annealing(Q, offset, sweeps=2000, seed=0):
    raise NotImplementedError


def qaoa_xy_mixer(W, A, reps):
    """W state per position slot + ring-XY mixer within each slot."""
    raise NotImplementedError


def plan_hop(state_i, state_j, a_max):
    """Return (dv, dt, trajectory) for each transfer option of one hop."""
    raise NotImplementedError


def animate(route, trajectories):
    raise NotImplementedError


if __name__ == "__main__":
    for n, red in [(3, False), (4, False), (4, True), (5, True)]:
        C, T = cost_matrices(n)
        W = edge_weights(C, T)
        print(n, "reduced" if red else "full", verify_qubo(W, 1.5, red))
