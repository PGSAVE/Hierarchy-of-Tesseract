"""Quantum particle (tight-binding electron) on the fractal lattices behind main.rs.

The chaos game  g <- (g + v) / 2  on the vertices +-e_i of an octahedron draws the
"octahedron flake"; its shadow along (1,1,1) is the hexagon of main.rs.  Here the
generation-n graph of that fractal (and of its relatives) carries a hopping electron:

    H = -t A   (A = adjacency matrix, t = 1),        L = D - A   (graph Laplacian).

Everything below is exact integer geometry plus standard linear algebra:
symmetry-adapted block diagonalisation (group O_h), effective resistances, and a
recursive Dirichlet-to-Neumann (Schur complement) renormalisation.

    pip install numpy scipy pillow matplotlib
    python research/quantum.py            # all sections: about 5 minutes on 2 threads, peak memory 3.7 GB
    python research/quantum.py a e        # only the named sections (a b c d e)
"""
import itertools
import os
import sys
import time
from collections import Counter
from fractions import Fraction

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):     # shared machine: 2 threads unless told otherwise
    os.environ.setdefault(_v, "2")

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from chaos import look_at

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
SEED = 0                      # the only randomness is the test vector in kpm_dos()
NQ = 6                        # generation used for the spectrum and the pictures
N_SCHUR_3D, N_SCHUR_4D = 9, 7  # deepest generations of the resistance renormalisation


# ---------------------------------------------------------------- graphs

def simplex(d):
    """Vertices e_1..e_{d+1} of the regular d-simplex (integer coordinates in R^{d+1})."""
    return np.eye(d + 1, dtype=np.int64)


def cross(d):
    """Vertices +-e_i: octahedron for d = 3, 16-cell for d = 4."""
    e = np.eye(d, dtype=np.int64)
    return np.concatenate([e, -e])


def cell_edges(V):
    """Edges of one cell: every pair of vertices except opposite ones (v, -v)."""
    return np.array([(a, b) for a in range(len(V)) for b in range(a + 1, len(V))
                     if np.any(V[a] + V[b] != 0)])


def key(X, B):
    """One int64 per integer point with |coordinates| <= B."""
    k = np.zeros(len(X), np.int64)
    for c in range(X.shape[1]):
        k = k * (2 * B + 1) + (X[:, c] + B)
    return k


class Index:
    """Row index of integer points inside a fixed point list (-1 if absent)."""

    def __init__(self, X):
        self.B = int(np.abs(X).max()) + 2
        k = key(X, self.B)
        self.order = np.argsort(k)
        self.sk = k[self.order]

    def __call__(self, P):
        P = np.atleast_2d(P)
        inside = np.abs(P).max(1) <= self.B
        k = key(np.where(inside[:, None], P, 0), self.B)
        pos = np.clip(np.searchsorted(self.sk, k), 0, len(self.sk) - 1)
        return np.where(inside & (self.sk[pos] == k), self.order[pos], -1)


def cell_centres(V, n):
    """Centres of the len(V)**n cells of generation n, scaled by 2^n (integers)."""
    C = np.zeros((1, V.shape[1]), np.int64)
    for _ in range(n):
        C = (2 * C[:, None, :] + V[None]).reshape(-1, V.shape[1])
    return C


def build_graph(V, n):
    """Generation-n graph of the IFS x -> (x + v)/2, v in V.

    Cells are the small polytopes C + V; coincident vertices are glued, coincident
    edges are kept once.  Returns node coordinates X (integers, scale 2^n), the edge
    list E, the number of cells sharing every edge, and the cell centres.
    """
    V = np.asarray(V, np.int64)
    C = cell_centres(V, n)
    P = (C[:, None, :] + V[None]).reshape(-1, V.shape[1])
    _, first, inv = np.unique(key(P, 2 ** (n + 1) + 1), return_index=True, return_inverse=True)
    X = P[first]
    inv = inv.reshape(-1, len(V))
    ce = cell_edges(V)
    a, b = inv[:, ce[:, 0]].ravel(), inv[:, ce[:, 1]].ravel()
    ek, mult = np.unique(np.minimum(a, b) * len(X) + np.maximum(a, b), return_counts=True)
    return X, np.stack([ek // len(X), ek % len(X)], 1), mult, C


def adjacency(N, E, w=None):
    A = sp.coo_matrix((np.ones(len(E)) if w is None else w, (E[:, 0], E[:, 1])), shape=(N, N))
    return (A + A.T).tocsr()


def laplacian(A):
    return (sp.diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()


# ---------------------------------------------------------------- symmetry

def signed_perms(dim):
    """All signed permutation matrices: O_h (48) for dim = 3, B_4 (384) for dim = 4."""
    out = []
    for p in itertools.permutations(range(dim)):
        for s in itertools.product([1, -1], repeat=dim):
            M = np.zeros((dim, dim), np.int64)
            M[np.arange(dim), list(p)] = s
            out.append(M)
    return out


def coord_perms(dim):
    """Permutation matrices: the symmetry group of the simplex e_1..e_dim."""
    out = []
    for p in itertools.permutations(range(dim)):
        M = np.zeros((dim, dim), np.int64)
        M[np.arange(dim), list(p)] = 1
        out.append(M)
    return out


def oh_irreps():
    """The 48 elements of O_h and real orthogonal matrices of its 10 irreps.

    Built from four ingredients of a signed permutation M: det M, the permutation
    |M| of the axes, its sign, and the proper rotation R = det(M) M.
    """
    G = signed_perms(3)
    b = np.array([[1, -1, 0], [1, 1, -2]], float)
    b /= np.linalg.norm(b, axis=1, keepdims=True)          # plane orthogonal to (1,1,1)
    reps = {k + p: [] for p in "gu" for k in ("A1", "A2", "E", "T1", "T2")}
    for M in G:
        det, P = round(np.linalg.det(M)), np.abs(M)
        sg, R = round(np.linalg.det(P)), (det * M).astype(float)
        base = {"A1": np.eye(1), "A2": sg * np.eye(1), "E": b @ P @ b.T, "T1": R, "T2": sg * R}
        for k, D in base.items():
            reps[k + "g"].append(D)
            reps[k + "u"].append(det * D)
    return G, reps


def simplex_irreps(d):
    """Symmetry group S_{d+1} of the gasket (d = 2) or tetrahedron (d = 3) with its irreps."""
    G = coord_perms(d + 1)

    def standard(P):
        b = np.linalg.qr(np.eye(len(P)) - 1.0 / len(P))[0][:, :len(P) - 1].T   # sum = 0 plane
        return b @ P @ b.T

    pairings = [{frozenset((0, k)), frozenset({1, 2, 3} - {k})} for k in (1, 2, 3)]
    reps = {"A1": [], "A2": [], "E": []} if d == 2 else {"A1": [], "A2": [], "E": [], "T1": [], "T2": []}
    for P in G:
        sg = round(np.linalg.det(P))
        reps["A1"].append(np.eye(1))
        reps["A2"].append(sg * np.eye(1))
        if d == 2:
            reps["E"].append(standard(P))
        else:
            sigma = P.argmax(0)                            # e_j -> e_sigma(j)
            img = [pairings.index({frozenset(int(sigma[a]) for a in pr) for pr in pg}) for pg in pairings]
            P3 = np.zeros((3, 3))
            P3[img, range(3)] = 1
            reps["E"].append(standard(P3))
            reps["T1"].append(standard(P))
            reps["T2"].append(sg * standard(P))
    return G, reps


def sign_flip_group(dim):
    """Abelian group Z_2^dim of coordinate sign flips with its 2^dim characters."""
    signs = list(itertools.product([1, -1], repeat=dim))
    G = [np.diag(s).astype(np.int64) for s in signs]
    reps = {"".join("+-"[c < 0] for c in chi):
            [np.array([[float(np.prod([c for c, s in zip(chi, g) if s < 0]))]]) for g in signs]
            for chi in signs}
    return G, reps


def node_perms(X, G):
    """perms[g, i] = index of the node g.x_i (the graph is invariant under G)."""
    idx = Index(X)
    perms = np.array([idx(X @ M.T) for M in G])
    assert perms.min() >= 0, "node set is not invariant"
    return perms


def adapted_basis(perms, D):
    """Orthonormal basis of the range of the projector P_11 of an irrep.

    P_11 = (d/|G|) sum_g D_11(g) g.  Restricted to this subspace the operator has every
    eigenvalue of the irrep exactly once (instead of d times).  Each basis vector lives
    on one orbit of G.  Returns the sparse N x nb matrix Q and the orbit of every column.
    """
    ng, N = perms.shape
    c11 = np.array([Dg[0, 0] for Dg in D]) * D[0].shape[0] / ng
    orb = perms.min(0)
    order = np.argsort(orb, kind="stable")
    so = orb[order]
    starts = np.r_[0, np.flatnonzero(so[1:] != so[:-1]) + 1, N]
    loc = np.empty(N, np.int64)
    rows, cols, vals, col_orbit = [], [], [], []
    for o, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
        idx, k = order[a:b], b - a
        loc[idx] = np.arange(k)
        P = np.zeros((k, k))
        np.add.at(P, (loc[perms[:, idx]], np.broadcast_to(np.arange(k), (ng, k))), c11[:, None])
        w, U = np.linalg.eigh((P + P.T) / 2)
        assert np.all((np.abs(w) < 1e-9) | (np.abs(w - 1) < 1e-9)), "not a projector"
        for j in np.flatnonzero(w > 0.5):
            rows.append(idx)
            cols.append(np.full(k, len(col_orbit)))
            vals.append(U[:, j])
            col_orbit.append(o)
    nb = len(col_orbit)
    if nb == 0:
        return sp.csr_matrix((N, 0)), np.zeros(0, np.int64)
    Q = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(N, nb)).tocsr()
    return Q, np.array(col_orbit)


def orbits(perms):
    """Orbit number of every node (same numbering as adapted_basis) and orbit sizes."""
    _, orbit, size = np.unique(perms.min(0), return_inverse=True, return_counts=True)
    return orbit, size


def block_spectrum(M, perms, reps, weights=False, keep=()):
    """Full spectrum of a G-invariant sparse matrix M from its symmetry blocks.

    Returns a list of dicts, one per irrep: name, dim d, eigenvalues w (each occurs d
    times in the full spectrum).  With weights=True also W[orbit, k] = total |psi_k|^2
    on the orbit, summed over the d partner states (so the symmetric density of level k
    on a node of that orbit is W / orbit size).  Irreps named in `keep` also return the
    basis Q and eigenvectors U (state k is Q @ U[:, k]).
    """
    n_orb = len(np.unique(perms.min(0)))
    out = []
    for name, D in reps.items():
        Q, col_orbit = adapted_basis(perms, D)
        if Q.shape[1] == 0:
            continue
        Hb = (Q.T @ M @ Q).toarray()
        blk = dict(name=name, d=D[0].shape[0])
        if not weights and name not in keep:
            blk["w"] = sla.eigvalsh(Hb, overwrite_a=True, check_finite=False)
        else:
            # "evd" (divide and conquer) copes with the huge degeneracies; "evr" does not
            blk["w"], U = sla.eigh(Hb, overwrite_a=True, check_finite=False, driver="evd")
            if weights:
                st = np.r_[0, np.flatnonzero(np.diff(col_orbit)) + 1]
                W = np.zeros((n_orb, len(blk["w"])), np.float32)
                W[col_orbit[st]] = blk["d"] * np.add.reduceat(U ** 2, st, axis=0)
                blk["W"] = W
            if name in keep:
                blk["Q"], blk["U"] = Q, U
        out.append(blk)
    return out


def full_spectrum(blocks):
    return np.sort(np.concatenate([np.repeat(b["w"], b["d"]) for b in blocks]))


def orbit_density(blocks, f):
    """Symmetric density sum_k f(E_k) |psi_k|^2, returned per orbit (total on the orbit)."""
    return sum(b["W"] @ f(b["w"]).astype(np.float32) for b in blocks).astype(float)


# ---------------------------------------------------------------- resistance

def stabiliser_quotient(X, E, a, b, mats):
    """Weighted quotient graph by the symmetries that fix both terminals a and b.

    The potential of a current a -> b is constant on orbits, so the network collapses
    to one node per orbit with conductance = number of edges between the two orbits.
    """
    stab = [M for M in mats if np.all(X[a] @ M.T == X[a]) and np.all(X[b] @ M.T == X[b])]
    B = int(np.abs(X).max()) + 1
    best = key(X, B)
    for M in stab:
        best = np.minimum(best, key(X @ M.T, B))
    _, lab = np.unique(best, return_inverse=True)
    i, j = lab[E[:, 0]], lab[E[:, 1]]
    W = sp.coo_matrix((np.ones((i != j).sum()), (i[i != j], j[i != j])),
                      shape=(lab.max() + 1,) * 2).tocsr()
    return W + W.T, lab[a], lab[b]


def resistance_float(W, a, b):
    """Effective resistance between nodes a and b of a weighted graph (sparse solve)."""
    keep = np.setdiff1d(np.arange(W.shape[0]), [b])
    rhs = np.zeros(W.shape[0])
    rhs[a] = 1.0
    phi = spl.spsolve(laplacian(W)[keep][:, keep].tocsc(), rhs[keep])
    return phi[np.searchsorted(keep, a)]


def resistance_exact(W, a, b):
    """The same in exact rational arithmetic (sparse Gaussian elimination on Fractions)."""
    W = W.tolil()
    deg = np.asarray(W.sum(1)).ravel()
    rows = {}
    for k in range(W.shape[0]):
        if k != b:
            rows[k] = {j: Fraction(-int(w)) for j, w in zip(W.rows[k], W.data[k]) if j != b}
            rows[k][k] = Fraction(int(deg[k]))
    rhs = {k: Fraction(int(k == a)) for k in rows}
    done = set()
    for p in [k for k in rows if k != a]:                 # eliminate everything but a
        rp, piv = rows[p], rows[p][p]
        for q in [q for q in rp if q != p and q not in done]:
            f = rows[q].pop(p) / piv
            for c, v in rp.items():
                if c != p and c not in done:
                    rows[q][c] = rows[q].get(c, 0) - f * v
            rhs[q] -= f * rhs[p]
        done.add(p)
    return rhs[a] / rows[a][a]


def corner_resistance(V, mats, n, exact=False, opposite=False):
    """Resistance between two corners of the generation-n graph (unit resistor per edge)."""
    X, E, _, _ = build_graph(V, n)
    idx = Index(X)
    a = idx(2 ** n * V[0])[0]
    b = idx(2 ** n * (-V[0] if opposite else V[1]))[0]
    W, qa, qb = stabiliser_quotient(X, E, a, b, mats)
    return resistance_exact(W, qa, qb) if exact else resistance_float(W, qa, qb)


def hull_edge_nodes(d, n):
    """Integer points on the edges of the cross-polytope with vertices +-2^n e_i.

    These are the only nodes through which a generation-n flake touches its neighbours.
    """
    L = 2 ** n
    k = np.arange(L + 1)
    pts = []
    for i, j in itertools.combinations(range(d), 2):
        for si, sj in itertools.product((1, -1), repeat=2):
            P = np.zeros((L + 1, d), np.int64)
            P[:, i], P[:, j] = si * (L - k), sj * k
            pts.append(P)
    P = np.concatenate(pts)
    return P[np.unique(key(P, L + 1), return_index=True)[1]]


def dtn_step(S, Bn, d, n, doubled=False):
    """Dirichlet-to-Neumann matrix of generation n+1 from that of generation n.

    S is the Schur complement of the Laplacian onto the hull-edge nodes Bn.  Glue 2d
    copies at +-2^n e_i, remove the edges counted twice on the shared segments
    0 .. 2^n (v + u), and eliminate every node that is not on the new hull.
    Exact up to rounding: no approximation is involved.
    """
    V, L = cross(d), 2 ** n
    allp = np.concatenate([Bn + L * v for v in V])
    _, first, inv = np.unique(key(allp, 2 * L + 1), return_index=True, return_inverse=True)
    U = allp[first]                                         # union of the copies' hull edges
    ui = Index(U)
    Bnext = hull_edge_nodes(d, n + 1)
    pos = np.full(len(U), -1)
    pos[ui(Bnext)] = np.arange(len(Bnext))                  # position among the kept nodes
    inner = pos < 0
    pos[inner] = np.arange(inner.sum())                     # position among the eliminated
    MII = np.zeros((inner.sum(),) * 2)
    MIB = np.zeros((inner.sum(), len(Bnext)))
    MBB = np.zeros((len(Bnext),) * 2)

    def add(rows, cols, block):
        ri, ci = inner[rows], inner[cols]
        for M, rm, cm in ((MII, ri, ci), (MIB, ri, ~ci), (MBB, ~ri, ~ci)):
            if rm.any() and cm.any():
                np.add.at(M, (pos[rows[rm]][:, None], pos[cols[cm]][None]), block[np.ix_(rm, cm)])

    for c in range(len(V)):
        ic = inv[c * len(Bn):(c + 1) * len(Bn)]
        add(ic, ic, S)
    if not doubled:
        k = np.arange(L + 1)[:, None]
        path = 2 * np.eye(L + 1) - np.eye(L + 1, k=1) - np.eye(L + 1, k=-1)
        path[0, 0] = path[L, L] = 1                         # Laplacian of a path of L edges
        for a, b in cell_edges(V):
            seg = ui(k * (V[a] + V[b])[None])
            add(seg, seg, -path)
    Y = sla.cho_solve(sla.cho_factor(MII, overwrite_a=True, check_finite=False), MIB,
                      check_finite=False)
    Sn = MBB - MIB.T @ Y
    return (Sn + Sn.T) / 2, Bnext


def dtn_tower(d, nmax, doubled=False):
    """Four scale-dependent quantities per generation from the exact renormalisation.

    Columns: resistance between adjacent corners, between opposite corners, and the
    energies of the harmonic functions with boundary values x and x^2 - y^2 on the hull
    edges.  If the resistance of a piece of size 2^n scales like rho^n, then the
    differences of the first two and the inverses of the last two all scale like rho^n.
    """
    V = cross(d)
    X, E, _, _ = build_graph(V, 0)
    Bn = hull_edge_nodes(d, 0)
    o = Index(X)(Bn)
    S = laplacian(adjacency(len(X), E)).toarray()[np.ix_(o, o)]
    rows = []
    for n in range(nmax + 1):
        if n:
            S, Bn = dtn_step(S, Bn, d, n - 1, doubled)
        bi, L = Index(Bn), 2 ** n

        def res(p, q):
            keep = np.setdiff1d(np.arange(len(S)), [q])
            rhs = np.zeros(len(S))
            rhs[p] = 1
            phi = sla.solve(S[np.ix_(keep, keep)], rhs[keep], assume_a="pos")
            return phi[np.searchsorted(keep, p)]

        a, b, c = (bi(L * v)[0] for v in (V[0], V[1], -V[0]))
        f = Bn[:, 0] / L
        g = (Bn[:, 0] ** 2 - Bn[:, 1] ** 2) / L ** 2
        rows.append([res(a, b), res(a, c), f @ S @ f, g @ S @ g])
    return np.array(rows)


def rho_sequences(T):
    """Successive estimates of rho from the columns of dtn_tower()."""
    dR = np.diff(T[:, :2], axis=0)
    return np.concatenate([dR[1:] / dR[:-1], T[1:-1, 2:] / T[2:, 2:]], axis=1)


def aitken(s):
    """Aitken's delta-squared extrapolation of the last three terms of a sequence."""
    a, b, c = s[-3:]
    return c - (c - b) ** 2 / ((c - b) - (b - a))


# ---------------------------------------------------------------- spectral dimension

def counting_function(lam):
    """Distinct non-zero eigenvalues and N(lambda) = number of eigenvalues <= lambda."""
    lam = np.sort(lam)[1:]                                 # drop the zero mode
    last = np.r_[np.diff(lam) > 1e-9 * lam[-1], True]
    return lam[last], np.flatnonzero(last) + 1.0


def ds_counting(lam, m, hi=(1.0, 0.5, 0.25), n_min=3):
    """d_s from N(lambda) ~ lambda^(d_s/2): log-log slope over several windows.

    N(lambda) of a self-similar graph is a power law times a log-periodic wobble whose
    period is one generation, i.e. a factor m in the count.  Every window therefore
    spans a whole number of generations: counts from N_hi / m^k to N_hi, with
    N_hi = N / m^(1 + hi) and the largest two k that leave n_min states at the bottom.
    Returns mean and spread over the windows.
    """
    x, N = counting_function(lam)
    out = []
    for h in hi:
        top = len(lam) / m ** (1 + h)
        kmax = int(np.log(top / n_min) / np.log(m))
        for k in (kmax, kmax - 1):
            lo, up = x[np.searchsorted(N, top / m ** k)], x[np.searchsorted(N, top)]
            g = np.geomspace(lo, up, 300)
            Ng = N[np.searchsorted(x, g, side="right") - 1]
            out.append(2 * np.polyfit(np.log(g), np.log(Ng), 1)[0])
    return np.mean(out), np.std(out)


def return_probability(lam, t):
    """P(t) = (1/N) sum_k exp(-lambda_k t) - 1/N: mean return probability of the
    continuous-time random walk generated by L, minus its t -> infinity limit."""
    lam = np.sort(lam)[1:]
    return np.array([np.exp(-lam * s).sum() for s in t]) / (len(lam) + 1)


def ds_return(lam, t_lo=(3, 6, 12), t_hi=(0.01, 0.03, 0.1)):
    """d_s from P(t) ~ t^(-d_s/2) for 1 << t << 1/lambda_1, several windows."""
    lam1 = np.sort(lam)[1]
    out = []
    for a in t_lo:
        for b in t_hi:
            t = np.geomspace(a, b / lam1, 100)
            out.append(-2 * np.polyfit(np.log(t), np.log(return_probability(lam, t)), 1)[0])
    return np.mean(out), np.std(out)


def kpm_dos(H, grid, moments=600, vectors=4, seed=SEED):
    """Density of states by the kernel polynomial method (Jackson kernel).

    Independent of any diagonalisation and of the symmetry machinery: only sparse
    matrix-vector products and a stochastic trace over random +-1 vectors.
    Returns the DOS on `grid`, normalised to 1; energy resolution ~ pi * bound / moments.
    """
    rng = np.random.default_rng(seed)
    A2 = abs(H) @ np.asarray(abs(H).sum(1))                 # row sums of |H|^2 bound the spectrum
    h = 1.01 * np.sqrt(A2.max())
    Hs = (H / h).tocsr()
    R = rng.choice([-1.0, 1.0], (H.shape[0], vectors))
    mu = np.zeros(moments)
    t0, t1 = R, Hs @ R
    mu[0], mu[1] = (R * t0).sum(), (R * t1).sum()
    for m in range(2, moments):
        t0, t1 = t1, 2 * (Hs @ t1) - t0
        mu[m] = (R * t1).sum()
    mu /= H.shape[0] * vectors
    k = np.arange(moments)
    q = np.pi / (moments + 1)
    jackson = ((moments - k + 1) * np.cos(q * k) + np.sin(q * k) / np.tan(q)) / (moments + 1)
    x = np.asarray(grid) / h
    ok = np.abs(x) < 1
    xc = np.where(ok, x, 0.0)
    T = np.cos(np.outer(k[1:], np.arccos(xc)))
    dens = (mu[0] * jackson[0] + 2 * (mu[1:] * jackson[1:]) @ T) / (np.pi * np.sqrt(1 - xc ** 2))
    return np.where(ok, dens / h, 0.0)


# ---------------------------------------------------------------- plotting helpers

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
DARK, DARK_INK, DARK_INK2 = "#101010", "#efefef", "#9c9c9c"


def plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as p
    p.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.titlesize": 11.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "lines.linewidth": 2, "lines.markersize": 6, "savefig.dpi": 150,
        "legend.frameon": False,
    })
    return p


def ru(x, digits=3):
    """Number with a decimal comma."""
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def say(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- (a) known cases

def simplex_spectra(d, n):
    """Spectra of L = D - A and of the random-walk Laplacian 1 - D^-1/2 A D^-1/2."""
    X, E, _, _ = build_graph(simplex(d), n)
    A = adjacency(len(X), E)
    deg = np.asarray(A.sum(1)).ravel()
    G, reps = simplex_irreps(d)
    perms = node_perms(X, G)
    Dm = sp.diags(deg ** -0.5)
    return (full_spectrum(block_spectrum(laplacian(A), perms, reps)),
            full_spectrum(block_spectrum((sp.identity(len(X)) - Dm @ A @ Dm).tocsr(), perms, reps)))


def decimation_defect(z_fine, z_coarse, R, tol=1e-8):
    """Eigenvalues z of the finer graph whose image R(z) is NOT in the coarser spectrum."""
    img = R(z_fine)
    pos = np.clip(np.searchsorted(z_coarse, img), 1, len(z_coarse) - 1)
    dist = np.minimum(np.abs(z_coarse[pos] - img), np.abs(z_coarse[pos - 1] - img))
    return z_fine[dist > tol]


def section_a():
    """Method check on the Sierpinski gasket and tetrahedron (known answers)."""
    say("\n=== (a) проверка метода: салфетка и тетраэдр Серпинского ===")
    res = {}
    for name, d, n in [("салфетка", 2, 8), ("тетраэдр", 3, 7)]:
        V, mats, m = simplex(d), coord_perms(d + 1), d + 1
        ds_exact = 2 * np.log(d + 1) / np.log(d + 3)
        R = [corner_resistance(V, mats, k, exact=True) for k in range(5)]
        ratios = {R[k + 1] / R[k] for k in range(4)}
        rho = ratios.pop()
        assert not ratios and rho == Fraction(d + 3, d + 1), "resistance scaling is not exact"
        lam, z = simplex_spectra(d, n)
        lam0, z0 = simplex_spectra(d, n - 1)
        tau = lam0[1] / lam[1]
        bad = decimation_defect(z, z0, lambda x: x * (d + 3 - 2 * d * x))
        r = dict(nodes=len(lam), ds_exact=ds_exact, rho=rho, R=R,
                 ds_rho=2 * np.log(m) / np.log(m * float(rho)),
                 ds_N=ds_counting(lam, m), ds_P=ds_return(lam), tau=tau,
                 ds_tau=2 * np.log(m) / np.log(tau), lam=lam,
                 exceptional=Counter(np.round(bad, 9)), n=n, d=d)
        r["z"] = {k: simplex_spectra(d, k)[1] for k in range(4, n)}
        r["z"][n] = z
        res[name] = r
        say(f"{name}: поколение {n}, узлов {r['nodes']}; ожидается d_s = {ds_exact:.5f}")
        say(f"   сопротивления между углами (точно): {', '.join(str(x) for x in R)};"
            f" отношение = {rho} во всех поколениях -> d_s = {r['ds_rho']:.5f}")
        say(f"   N(lambda): d_s = {r['ds_N'][0]:.3f} +- {r['ds_N'][1]:.3f};"
            f"   P(t): d_s = {r['ds_P'][0]:.3f} +- {r['ds_P'][1]:.3f}")
        say(f"   lambda_1(n-1)/lambda_1(n) = {tau:.6f} (ожидается {d + 3}) -> d_s = {r['ds_tau']:.5f}")
        say(f"   спектральная децимация z -> z({d + 3} - {2 * d} z): из {len(z)} уровней не"
            f" попадают в спектр предыдущего поколения {len(bad)}: {dict(r['exceptional'])}")
    return res


# ---------------------------------------------------------------- (b) octahedron flake

def levels(w, tol=1e-9):
    """Distinct levels of a sorted spectrum and their multiplicities."""
    starts = np.flatnonzero(np.r_[True, np.diff(w) > tol])
    return w[starts], np.diff(np.r_[starts, len(w)])


def ring_states(n, d=3):
    """Explicit zero-energy states of the generation-n fractal on +-e_1..+-e_d (n >= 2).

    For each generation-1 sub-flake and each pair of axes j, k across the direction i
    that points to the parent's centre: amplitudes +1, -1, +1, -1 around the square of
    the four edge midpoints c +- e_j +- e_k.  That is (d-1)(d-2)/2 states per sub-flake:
    6^(n-1) states for the octahedron flake, 3 * 8^(n-1) in 4D.
    Returns the node set X and an integer sparse matrix whose columns are the states.
    """
    V = cross(d)
    X = build_graph(V, n)[0]
    c = 2 * cell_centres(V, n - 1)
    axis = np.arange(len(c)) % (2 * d) % d                  # direction of the last address digit
    e = np.eye(d, dtype=np.int64)
    idx = Index(X)
    rows, cols, vals = [], [], []
    for m, (j, k) in enumerate(itertools.combinations(range(1, d), 2)):
        for sj, sk in itertools.product((1, -1), repeat=2):
            rows.append(idx(c + sj * e[(axis + j) % d] + sk * e[(axis + k) % d]))
            cols.append(np.arange(len(c)) + m * len(c))
            vals.append(np.full(len(c), -sj * sk))
    shape = (len(X), len(c) * (d - 1) * (d - 2) // 2)
    return X, sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                            shape=shape).tocsr()


def compact_states(A, X, n, level, g):
    """How many eigenstates of `level` live strictly inside one generation-g sub-flake.

    For each of the 6^(n-g) sub-flakes S: dimension of {psi supported in S, A psi =
    level psi}, i.e. the nullity of the columns S of (A - level).  Returns the set of
    these numbers over all sub-flakes and the dimension spanned by all such states.
    """
    V = cross(3)
    Xg = build_graph(V, g)[0]
    idx = Index(X)
    Acsc = A.tocsc()
    dims, found = set(), []
    for c in cell_centres(V, n - g) * 2 ** g:
        S = idx(Xg + c)
        cols = Acsc[:, S]
        rows = np.union1d(np.unique(cols.indices), S)
        M = cols[rows].toarray()
        M[np.searchsorted(rows, S), np.arange(len(S))] -= level
        sv = np.linalg.svd(M, full_matrices=True)
        null = sv[2][(sv[1] > 1e-8).sum():]
        dims.add(len(null))
        if len(null):
            full = np.zeros((len(null), len(X)))
            full[:, S] = null
            found.append(full)
    span = (np.linalg.svd(np.concatenate(found), compute_uv=False) > 1e-8).sum() if found else 0
    return dims, span


def section_b(Lspec):
    """Counts, spectrum, localised states, self-similarity and d_s of the flake."""
    say("\n=== (b) октаэдрическая снежинка ===")
    V = cross(3)
    G, reps = oh_irreps()
    res = {"counts": [], "H": {}, "L": Lspec}
    for n in range(9):
        X, E, mult, _ = build_graph(V, n)
        N, M = 2 * 6 ** n + 3 * 2 ** n + 1, 9 * 6 ** n + 3 * 2 ** n
        assert (len(X), len(E)) == (N, M) and mult.max() <= 2
        assert (mult == 2).sum() == 3 * 6 ** n - 3 * 2 ** n
        res["counts"].append((n, 6 ** n, N, M))
    say("узлы N_n = 2*6^n + 3*2^n + 1, рёбра E_n = 9*6^n + 3*2^n: проверено перебором для n = 0..8")
    say("   n, клеток, узлов, рёбер:", res["counts"])
    X, E, _, _ = build_graph(V, 4)
    deg = np.asarray(adjacency(len(X), E).sum(1)).ravel().astype(int)
    res["degrees"] = sorted((int(a), int(b)) for a, b in Counter(deg).items())
    near = sum(int((Index(X)(X + np.array(dv)) >= 0).sum()) for dv in itertools.product((-1, 0, 1), repeat=3)
               if np.abs(dv).sum() == 2) // 2
    res["nn_pairs"] = (near, len(E))
    say(f"   степени узлов (n = 4): {res['degrees']}; пар узлов на расстоянии sqrt2: {near},"
        f" из них рёбер графа: {len(E)}")

    # spectra of H = -A for generations 1..NQ (orbit weights and some eigenvectors at NQ)
    for n in range(1, NQ + 1):
        t0 = time.time()
        X, E, _, _ = build_graph(V, n)
        A = adjacency(len(X), E)
        perms = node_perms(X, G)
        blocks = block_spectrum(-A, perms, reps, weights=(n == NQ), keep=("A1g", "T1u") if n == NQ else ())
        w = full_spectrum(blocks)
        res["H"][n] = w
        if n <= 4:
            assert np.abs(w - np.linalg.eigvalsh(-A.toarray())).max() < 1e-10
        if n == NQ:
            res.update(X=X, E=E, A=A, perms=perms, blocks=blocks)
        say(f"   спектр H, поколение {n}: {len(w)} состояний, [{w[0]:.5f}, {w[-1]:.5f}], {time.time() - t0:.1f} с")
    say("   блочная диагонализация совпадает с плотной до 1e-10 (поколения 1-4)")

    # degenerate levels
    say("вырожденные уровни (кратность > 3 = больше размерности любого неприводимого представления O_h):")
    res["families"] = {}
    for n in range(1, NQ + 1):
        lv, mu = levels(res["H"][n])
        fam = Counter(mu[mu > 3])
        prev = res["H"].get(n - 1)
        if n >= 3:                                          # every such level existed one generation earlier
            assert np.isin(np.round(lv[mu > 3], 7), np.round(levels(prev)[0], 7)).all()
        res["families"][n] = dict(N=len(res["H"][n]), distinct=len(lv),
                                  fam=sorted((int(a), int(b)) for a, b in fam.items()),
                                  frac=float(mu[mu > 3].sum() / mu.sum()), zero=int(mu[np.abs(lv) < 1e-9].sum()))
        say(f"   n={n}: уровней {len(lv)}, кратность нулевого уровня {res['families'][n]['zero']},"
            f" семейства (кратность, число уровней) {res['families'][n]['fam']},"
            f" доля состояний {res['families'][n]['frac']:.4f}")
    say("   каждый такой уровень поколения n >= 3 уже был уровнем поколения n-1 (проверено)")
    lv, mu = levels(res["H"][NQ])
    res["big_levels"] = [(float(a), int(b)) for a, b in zip(lv[mu >= 6 ** (NQ - 2)], mu[mu >= 6 ** (NQ - 2)])]
    say(f"   самые вырожденные уровни (E, кратность), n={NQ}: {res['big_levels']}")

    # explicit ring states: exact integer check
    for n in range(2, NQ + 1):
        Xn, Psi = ring_states(n)
        An = adjacency(len(Xn), build_graph(V, n)[1])
        assert abs(An @ Psi).max() == 0 and abs(Psi).sum(1).max() == 1 and abs(Psi).sum(0).min() == 4
        assert Psi.shape[1] == 6 ** (n - 1)
    say(f"   кольцевые состояния (4 узла, +-1): A psi = 0 точно, носители не пересекаются, n = 2..{NQ}")

    # compact support of the inherited levels, generation 4
    X4, E4, _, _ = build_graph(V, 4)
    A4 = adjacency(len(X4), E4)
    lv, mu = levels(res["H"][4])
    ok = []
    for a, k in zip(lv[mu > 3], mu[mu > 3]):
        g = 4 - int(round(np.log(k) / np.log(6)))
        dims, span = compact_states(A4, X4, 4, -a, g)
        ok.append(dims == {1} and span == k and compact_states(A4, X4, 4, -a, g - 1)[1] == 0)
    res["compact"] = (len(ok), int(np.sum(ok)))
    say(f"   поколение 4: {len(ok)} вырожденных уровней; у {int(np.sum(ok))} из них ровно одно состояние на"
        " под-снежинку нужного размера, эти состояния натягивают весь уровень, а в под-снежинках"
        " поменьше таких состояний нет")

    # gaps
    res["gaps"] = {}
    for n in (4, 5, 6):
        w = res["H"][n]
        gap = np.diff(w)
        top = sorted(np.argsort(gap)[::-1][:6])
        res["gaps"][n] = [(float(w[i]), float(w[i + 1]), float(gap[i]), int(i + 1)) for i in top]
        say(f"   щели n={n} (низ, верх, ширина, состояний ниже):",
            [(round(a, 4), round(b, 4), round(c, 4), k) for a, b, c, k in res["gaps"][n]])

    # independent check without symmetry or diagonalisation, and one generation further
    edges = np.arange(-10.75, 5.0, 1.0)                     # windows of width 1, away from the big levels
    grid = np.linspace(edges[0], edges[-1], 6001)
    exact = np.histogram(res["H"][NQ], edges)[0] / len(res["H"][NQ])
    res["kpm"] = {"edges": edges, "exact": exact}
    for n in (NQ, NQ + 1):
        Xn, En, _, _ = build_graph(V, n)
        dos = kpm_dos(-adjacency(len(Xn), En), grid)
        res["kpm"][n] = np.diff(np.interp(edges, grid, np.cumsum(dos) * (grid[1] - grid[0])))
    say(f"   метод ядерных полиномов (без симметрии и диагонализации): доли состояний в окнах шириной 1"
        f" отличаются от точных не больше чем на {np.abs(res['kpm'][NQ] - exact).max():.4f} (поколение {NQ});"
        f" поколение {NQ + 1} ({2 * 6 ** (NQ + 1) + 3 * 2 ** (NQ + 1) + 1} узлов) против поколения {NQ}:"
        f" не больше {np.abs(res['kpm'][NQ + 1] - exact).max():.4f}")

    # spectral dimension: spectrum of L and resistance renormalisation
    lam = Lspec[NQ]
    res["ds_N"], res["ds_P"] = ds_counting(lam, 6), ds_return(lam)
    taus = np.array([Lspec[n][1] / Lspec[n + 1][1] for n in range(1, NQ)])
    res["taus"], res["tau_ext"] = taus, aitken(taus)
    say(f"спектральная размерность: N(lambda): {res['ds_N'][0]:.3f} +- {res['ds_N'][1]:.3f};"
        f" P(t): {res['ds_P'][0]:.3f} +- {res['ds_P'][1]:.3f}")
    say(f"   lambda_1(n)/lambda_1(n+1): {np.round(taus, 5)}; экстраполяция Эйткена tau = {res['tau_ext']:.4f}"
        f" -> d_s = {2 * np.log(6) / np.log(res['tau_ext']):.4f}")
    t0 = time.time()
    R_exact = [[corner_resistance(V, signed_perms(3), n, exact=True, opposite=o) for n in range(4)]
               for o in (False, True)]
    res["R_exact"] = R_exact
    say("   точные сопротивления между противоположными углами, n = 0..3:", ", ".join(str(x) for x in R_exact[1]))
    say("   отношения соседних:", [f"{float(R_exact[1][k + 1] / R_exact[1][k]):.6f}" for k in range(3)],
        "- не постоянны")
    T = dtn_tower(3, N_SCHUR_3D)
    direct = [corner_resistance(V, signed_perms(3), 6, opposite=o) for o in (False, True)]
    assert np.abs(T[6, :2] - direct).max() < 1e-9, "renormalisation disagrees with the direct solve"
    Td = dtn_tower(3, N_SCHUR_3D, doubled=True)
    seq, seqd = rho_sequences(T), rho_sequences(Td)
    ext = np.array([aitken(seq[:, k]) for k in range(4)] + [aitken(seqd[:, k]) for k in range(4)])
    res.update(T=T, Td=Td, seq=seq, seqd=seqd, rho_ext=ext, rho=ext.mean(), rho_err=np.ptp(ext) / 2)
    rho = res["rho"]
    res["ds"] = 2 * np.log(6) / np.log(6 * rho)
    res["ds_err"] = 2 * np.log(6) / np.log(6 * rho) ** 2 / rho * res["rho_err"]
    res["dw"] = np.log2(6 * rho)
    say(f"   ренормализация до поколения {N_SCHUR_3D} ({time.time() - t0:.0f} с);"
        " совпадает с прямым решением (n = 6) до 1e-9")
    say("   R (соседние углы), R (противоположные):", np.round(T[:, :2], 6).tolist())
    say("   оценки rho по поколениям [соседние углы, противоположные, энергия x, энергия x^2-y^2]:")
    for row in seq[-4:]:
        say("     ", np.round(row, 6))
    say("   то же при удвоенном перескоке на общих рёбрах:", np.round(seqd[-1], 6))
    say(f"   экстраполяции Эйткена (8 последовательностей): {np.round(ext, 6)}")
    say(f"   rho = {rho:.6f} +- {res['rho_err']:.6f};   2^(-1/3) = {2 ** (-1 / 3):.6f}")
    say(f"   d_s = 2 ln6 / ln(6 rho) = {res['ds']:.5f} +- {res['ds_err']:.5f};   d_w = log2(6 rho) = {res['dw']:.5f};"
        f"   d_f = {np.log2(6):.5f}")
    return res


def laplacian_spectra_flake(nmax):
    """Spectra of L = D - A of the flake for generations 1..nmax (symmetry blocks)."""
    G, reps = oh_irreps()
    out = {}
    for n in range(1, nmax + 1):
        X, E, _, _ = build_graph(cross(3), n)
        out[n] = full_spectrum(block_spectrum(laplacian(adjacency(len(X), E)), node_perms(X, G), reps))
    return out


# ---------------------------------------------------------------- (c) electron density pictures

def shadow_table(X, values, n):
    """Sum node values over nodes with the same shadow along (1,1,1).

    The shadow of the integer point (x, y, z) is the triangular-lattice site
    (u, v) = (x - z, y - z).  Returns the table T[u + 2^n, v + 2^n].
    """
    R = 2 ** n
    T = np.zeros((2 * R + 1, 2 * R + 1))
    np.add.at(T, (X[:, 0] - X[:, 2] + R, X[:, 1] - X[:, 2] + R), values)
    return T


def hex_pixels(n, size=720):
    """For every pixel the nearest shadow-lattice site (same view as look_at((1,1,1)))."""
    R = 2 ** n
    P, _ = look_at((1, 1, 1))
    p1, p2 = P[:, 0], P[:, 1]                               # shadows of e1 and e2
    ext = 1.03 * R * np.linalg.norm(p1)
    xs = ((np.arange(size) + 0.5) / size * 2 - 1) * ext
    gx, gy = np.meshgrid(xs, -xs)
    Mi = np.linalg.inv(np.stack([p1, p2], 1))
    a, b = Mi[0, 0] * gx + Mi[0, 1] * gy, Mi[1, 0] * gx + Mi[1, 1] * gy
    best = np.full(gx.shape, np.inf)
    u, v = np.zeros(gx.shape, np.int64), np.zeros(gx.shape, np.int64)
    for da, db in itertools.product((0, 1), repeat=2):
        ua, ub = np.floor(a) + da, np.floor(b) + db
        dist = (gx - ua * p1[0] - ub * p2[0]) ** 2 + (gy - ua * p1[1] - ub * p2[1]) ** 2
        m = dist < best
        best[m], u[m], v[m] = dist[m], ua[m], ub[m]
    ok = (np.abs(u) <= R) & (np.abs(v) <= R)
    return np.where(ok, u, 0) + R, np.where(ok, v, 0) + R, ok


SEQ = ["#101010", "#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#cce3fd", "#ffffff"]   # one hue, dark -> light
DIV = ["#84b9f3", "#338ced", "#2a2a2a", "#eb6263", "#f6b0b0"]                         # blue - neutral - red


def ramp(colors, x):
    """Piecewise-linear colour ramp; x in [0, 1] -> RGB."""
    c = np.array([[int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)] for h in colors])
    pos = np.linspace(0, 1, len(c))
    return np.stack([np.interp(x, pos, c[:, k]) for k in range(3)], -1)


def log_picture(T, mask, pix, decades):
    """Log-brightness picture of a shadow table: `decades` orders of magnitude below the maximum."""
    u, v, ok = pix
    x = np.clip(1 + np.log10(np.maximum(T / T.max(), 1e-300)) / decades, 0, 1)
    rgb = ramp(SEQ, x)[u, v]
    rgb[~(ok & mask[u, v])] = ramp(SEQ, 0.0)
    return rgb


def dark_panels(p, pictures, titles, cols, path, scales=(), notes=None):
    """Grid of pictures on a dark sheet.  `scales` = [(ramp colours, left, right, caption), ...]."""
    rows = (len(pictures) + cols - 1) // cols
    foot = 0.8 if scales else 0.08
    H = 4.45 * rows + foot
    fig = p.figure(figsize=(4.1 * cols, H), facecolor=DARK)
    gs = fig.add_gridspec(rows, cols, left=0.012, right=0.988, top=1 - 0.34 / H, bottom=(foot + 0.32) / H,
                          wspace=0.04, hspace=0.2)
    for k, (img, title) in enumerate(zip(pictures, titles)):
        ax = fig.add_subplot(gs[k // cols, k % cols])
        ax.imshow(img, interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(title, color=DARK_INK, fontsize=10.5, loc="left", fontweight="bold", pad=5)
        if notes:
            ax.text(0.0, -0.015, notes[k], transform=ax.transAxes, color=DARK_INK2, fontsize=9.2, va="top")
    bar = 1.7 / (4.1 * cols)                                # bar width as a fraction of the sheet
    for k, (colors, left, right, caption) in enumerate(scales):
        x0 = (k + 0.5) / len(scales) - bar / 2
        ax = fig.add_axes([x0, 0.5 / H, bar, 0.12 / H])
        ax.imshow(ramp(colors, np.linspace(0, 1, 256))[None], aspect="auto")
        ax.set_axis_off()
        fig.text(x0 - 0.008, 0.56 / H, left, color=DARK_INK2, ha="right", va="center", fontsize=9.2)
        fig.text(x0 + bar + 0.008, 0.56 / H, right, color=DARK_INK2, ha="left", va="center", fontsize=9.2)
        fig.text(x0 + bar / 2, 0.27 / H, caption, color=DARK_INK2, ha="center", va="center", fontsize=9.2)
    fig.savefig(path, facecolor=DARK, dpi=150)
    p.close(fig)


def log_correlation(Ta, Tb, mask):
    """Pearson correlation of log10 of two shadow tables over the hexagon sites."""
    a, b = np.log10(np.maximum(Ta[mask], 1e-300)), np.log10(np.maximum(Tb[mask], 1e-300))
    lo = np.log10(Ta[mask].max()) - 12                     # ignore exact zeros of compact states
    a, b = np.maximum(a, lo), np.maximum(b, np.log10(Tb[mask].max()) - 12)
    return float(np.corrcoef(a, b)[0, 1])


def ratio_picture(T, Tref, mask, pix, span):
    """Diverging picture of log2(T / Tref) (both normalised to 1), clipped to +-span."""
    u, v, ok = pix
    r = np.log2(np.maximum(T / T.sum(), 1e-300) / np.maximum(Tref / Tref.sum(), 1e-300))
    rgb = ramp(DIV, np.clip(0.5 + r / (2 * span), 0, 1))[u, v]
    rgb[~(ok & mask[u, v])] = ramp(SEQ, 0.0)
    return rgb


def gauss(E, sigma):
    return lambda e: np.exp(-(e - E) ** 2 / (2 * sigma ** 2)) / (sigma * np.sqrt(2 * np.pi))


def at_level(E):
    return lambda e: (np.abs(e - E) < 1e-8).astype(float)


def section_c(rb):
    """Electron densities of the generation-NQ flake, projected along (1,1,1)."""
    say("\n=== (c) распределение электронов: тень вдоль (1,1,1) ===")
    p, n, V = plt(), NQ, cross(3)
    X, perms, blocks, w = rb["X"], rb["perms"], rb["blocks"], rb["H"][NQ]
    N = len(X)
    orbit, osize = orbits(perms)
    deg = np.asarray(rb["A"].sum(1)).ravel().astype(int)

    def density(f):
        return (orbit_density(blocks, f) / osize)[orbit]

    def shadow(dens):
        return shadow_table(X, dens, n)

    # classical reference: every chaos-game point of level n spread over the 6 vertices of its cell
    member = np.zeros(N)
    idx = Index(X)
    for v in V:
        np.add.at(member, idx(cell_centres(V, n) + v), 1.0)
    Tcl, Tnodes = shadow(member / 6), shadow(np.ones(N))
    mask = Tnodes > 0
    pix = hex_pixels(n)

    # half filling: N/2 electrons per spin direction, the level at E_F shared equally
    lv, mu = levels(w)
    cum = np.cumsum(mu)
    kF = np.searchsorted(cum, N / 2)
    EF, part = lv[kF], (N / 2 - (cum[kF] - mu[kF])) / mu[kF]
    n_half = density(lambda e: np.where(e < EF - 1e-9, 1.0, np.where(np.abs(e - EF) <= 1e-9, part, 0.0)))
    assert abs(n_half.sum() - N / 2) < 1e-2
    occ = {d: (float(n_half[deg == d].mean()), float(n_half[deg == d].min()), float(n_half[deg == d].max()))
           for d in (4, 7, 12)}

    A1, T1 = ([b for b in blocks if b["name"] == k][0] for k in ("A1g", "T1u"))
    state = lambda b, k: np.asarray(b["Q"] @ b["U"][:, k]) ** 2
    k3, kf = np.argmin(np.abs(A1["w"] + 3)), np.argmin(np.abs(A1["w"] - EF))
    maps = {
        "chaos": (member / member.sum(), "игра в хаос"),
        "ground": (state(A1, 0), f"основное состояние, E = {A1['w'][0]:.3f}"),
        "p": (state(T1, 0), f"E = {T1['w'][0]:.3f}"),
        "mid": (state(A1, k3), f"E = {A1['w'][k3]:.3f}"),
        "fermi": (state(A1, kf), f"E = {A1['w'][kf]:.3f}"),
        "top": (state(A1, -1), f"E = {A1['w'][-1]:.3f}"),
        "flat": (density(at_level(0.0)), "уровень E = 0"),
        "sqrt2": (density(at_level(np.sqrt(2))), "уровень E = 1,414"),
        "half": (n_half, "половинное заполнение"),
        "ldos_lo": (density(gauss(-9.0, 0.1)), "LDOS E = -9,0"),
        "ldos_mid": (density(gauss(-3.0, 0.05)), "LDOS E = -3,0"),
        "ldos_f": (density(gauss(EF, 0.05)), f"LDOS E = E_F = {EF:.3f}"),
    }
    out = dict(EF=float(EF), occ=occ, maps={k: v[0] for k, v in maps.items()}, stats={})
    say(f"уровень Ферми при половинном заполнении: E_F = {EF:.4f}; средняя занятость узла по числу соседей"
        f" (4, 7, 12): {occ[4][0]:.3f}, {occ[7][0]:.3f}, {occ[12][0]:.3f};"
        f" разброс по всем узлам {n_half.min():.3f}..{n_half.max():.3f}")
    say("   карта: корреляция r логарифма тени с игрой в хаос (и с тенью «все узлы поровну»);"
        " доля веса на узлах с 12 соседями; число участия 1/sum p^2;"
        " доля пикселей шестиугольника с нулевой плотностью")
    for k, (m, label) in maps.items():
        pr = m.sum() ** 2 / (m ** 2).sum()
        T = shadow(m)
        st = (log_correlation(T, Tcl, mask), log_correlation(T, Tnodes, mask),
              float(m[deg == 12].sum() / m.sum()), float(pr), float((T[mask] < 1e-12 * T.max()).mean()))
        out["stats"][k] = st
        say(f"   {label:38s} r = {st[0]:.3f} (с тенью всех узлов {st[1]:.3f})   вес на 12-соседных {st[2]:.3f}"
            f"   участие {st[3]:.0f} из {N}   пустых пикселей {st[4]:.3f}")
    say(f"   доля узлов с 12 соседями: {(deg == 12).mean():.3f}")

    pic = lambda k, dec: log_picture(shadow(maps[k][0]), mask, pix, dec)
    seq = (SEQ, "меньше", "больше", "плотность электрона (логарифмическая шкала)")
    occ_map = np.where(mask, shadow(n_half) / np.maximum(Tnodes, 1), 0.5)
    u, v, ok = pix
    occ_img = ramp(DIV, np.clip(0.5 + (occ_map - 0.5) / 0.2, 0, 1))[u, v]
    occ_img[~(ok & mask[u, v])] = ramp(SEQ, 0.0)
    dark_panels(p, [pic("chaos", 2), pic("half", 2), pic("ground", 3), occ_img],
                ["Игра в хаос (классика)", "Все электроны: зона заполнена наполовину",
                 "Один электрон в основном состоянии", "Занятость узлов при половинном заполнении"],
                2, os.path.join(FIG, "q_density_vs_chaos.png"),
                scales=[seq, (DIV, "0,4", "0,6", "занятость узла (0,5 — в среднем)")],
                notes=[f"6⁶ = {6 ** n} точек, яркость: 2 порядка", f"{N} узлов, яркость: 2 порядка",
                       f"E = {ru(A1['w'][0])}, яркость: 3 порядка", "среднее по узлам, попавшим в пиксель"])
    dark_panels(p, [pic("p", 4), pic("mid", 4), pic("fermi", 4), pic("top", 4), pic("flat", 2), pic("sqrt2", 3)],
                [f"Низ зоны (второй уровень): E = {ru(T1['w'][0])}", f"Середина зоны: E = {ru(A1['w'][k3])}",
                 f"У уровня Ферми: E = {ru(A1['w'][kf])}", f"Верх зоны: E = {ru(A1['w'][-1])}",
                 "Запертые состояния: уровень E = 0", "Запертые состояния: уровень E = 1,414"],
                3, os.path.join(FIG, "q_states.png"), scales=[seq],
                notes=["одно состояние, 4 порядка", "одно состояние, 4 порядка", "одно состояние, 4 порядка",
                       "одно состояние, 4 порядка", f"сумма {6 ** (n - 1)} состояний, 2 порядка",
                       f"сумма {6 ** (n - 2)} состояний, 3 порядка"])
    ld = ["ldos_lo", "ldos_mid", "ldos_f"]
    dark_panels(p, [pic(k, 3) for k in ld] + [ratio_picture(shadow(maps[k][0]), Tcl, mask, pix, 1.5) for k in ld],
                ["LDOS у дна зоны: E = −9,0", "LDOS в середине: E = −3,0", f"LDOS на уровне Ферми: E = {ru(EF)}",
                 "…делённая на игру в хаос", "…делённая на игру в хаос", "…делённая на игру в хаос"],
                3, os.path.join(FIG, "q_ldos.png"),
                scales=[seq, (DIV, "в 2,8 раза меньше", "в 2,8 раза больше", "отношение к игре в хаос")],
                notes=["ширина окна 0,1; 3 порядка", "ширина окна 0,05; 3 порядка", "ширина окна 0,05; 3 порядка",
                       "", "", ""])
    return out


# ---------------------------------------------------------------- (d) dimension of wave functions

def box_table(coords, mu, R, above=None):
    """Box statistics of a measure on integer points, for box sides s = 1, 2, 4, ..., R.

    Columns: s, number of boxes that contain a point (with mu > `above` if given),
    sum over boxes of (box mass)^2.  Slopes in log s give -D0 and +D2.
    """
    mu = mu / mu.sum()
    sel = np.ones(len(mu), bool) if above is None else mu > above
    rows = []
    for k in range(int(np.log2(R)) + 1):
        s = 2 ** k
        _, inv = np.unique(key((coords + R) // s, 2 * R // s + 2), return_inverse=True)
        rows.append((s, len(np.unique(inv[sel])), (np.bincount(inv, weights=mu) ** 2).sum()))
    return np.array(rows)


def subflake_table(X, mu, n, above=None):
    """The same statistics with the natural boxes of the fractal: its sub-flakes.

    Box of size 2^k = one of the 6^(n-k) sub-flakes of generation k; a node shared by
    several sub-flakes gives each an equal part of its mass.  With these boxes the
    uniform measure on the cells has exactly D0 = D2 = log2(6), so nothing has to be
    calibrated.
    """
    V = cross(3)
    C, idx = cell_centres(V, n), Index(X)
    node = np.stack([idx(C + v) for v in V], 1)             # node[cell, vertex]
    cell = np.repeat(np.arange(len(C)), len(V))
    mu = mu / mu.sum()
    hot = np.ones(len(mu), bool) if above is None else mu > above
    rows = []
    for k in range(n + 1):
        pair = np.unique(node.ravel() * len(C) + cell // 6 ** k)    # (node, sub-flake) incidences
        nd, sf = pair // len(C), pair % len(C)
        share = mu[nd] / np.bincount(nd, minlength=len(mu))[nd]
        rows.append((2 ** k, len(np.unique(sf[hot[nd]])), (np.bincount(sf, weights=share) ** 2).sum()))
    return np.array(rows)


def box_dims(tab, lo=2, hi=16):
    """(D0, D2): least-squares slopes of the box table between box sides lo and hi."""
    m = (tab[:, 0] >= lo) & (tab[:, 0] <= hi)
    ls = np.log(tab[m, 0])
    return -np.polyfit(ls, np.log(tab[m, 1]), 1)[0], np.polyfit(ls, np.log(tab[m, 2]), 1)[0]


def section_d(rb, rc):
    """Box-counting and correlation dimensions of |psi|^2, in 3D and in the shadow."""
    say("\n=== (d) «размерность волновой функции» ===")
    X, R = rb["X"], 2 ** NQ
    names = {"chaos": "игра в хаос (эталон)", "half": "половинное заполнение", "ldos_f": "LDOS на уровне Ферми",
             "ldos_lo": "LDOS у дна зоны, E = -9", "flat": "уровень E = 0 (запертые)",
             "sqrt2": "уровень E = 1,414 (запертые)", "mid": "одно состояние, E = -3,01",
             "fermi": "одно состояние у E_F", "ground": "основное состояние", "top": "верх зоны"}
    out = {"tables": {}, "dims": {}, "names": names}
    uv = np.stack([X[:, 0] - X[:, 2], X[:, 1] - X[:, 2]], 1)
    say("   мера: D2 в 3D | D2 тени | box-counting в 3D: узлы с весом > половины среднего / > 10 % максимума")
    for k, label in names.items():
        mu = rc["maps"][k] / rc["maps"][k].sum()
        t3, t2 = subflake_table(X, mu, NQ), box_table(uv, mu, R)
        d = dict(D2_3d=box_dims(t3)[1], D2_2d=box_dims(t2)[1],
                 D0_half_mean=box_dims(subflake_table(X, mu, NQ, above=0.5 * mu.mean()))[0],
                 D0_tenth_max=box_dims(subflake_table(X, mu, NQ, above=0.1 * mu.max()))[0],
                 n_half_mean=int((mu > 0.5 * mu.mean()).sum()), n_tenth_max=int((mu > 0.1 * mu.max()).sum()))
        out["tables"][k], out["dims"][k] = (t3, t2), d
        say(f"   {label:30s} {d['D2_3d']:.3f} | {d['D2_2d']:.3f} | {d['D0_half_mean']:.3f} ({d['n_half_mean']} узлов)"
            f" / {d['D0_tenth_max']:.3f} ({d['n_tenth_max']} узлов)")
    say(f"   для сравнения: d_f = {np.log2(6):.4f}; D2 классической тени = {np.log2(9 - 3 * np.sqrt(3)):.4f};"
        " наклоны по размерам 2..16 (три удвоения);"
        " в 3D ящики - под-снежинки, в тени - ромбы решётки")
    return out


# ---------------------------------------------------------------- (e) the 4D relative

def section_e():
    """16-cell fractal in 4D: counts, spectrum (generation 4), localised states, d_s."""
    say("\n=== (e) фрактал 16-ячейника, 4D ===")
    V = cross(4)
    res = {"counts": [], "H": {}, "L": {}, "fam": {}}
    for n in range(7):
        X, E, mult, _ = build_graph(V, n)
        assert (len(X), len(E)) == (3 * 8 ** n + 4 * 2 ** n + 1, 20 * 8 ** n + 4 * 2 ** n) and mult.max() <= 2
        res["counts"].append((n, 8 ** n, len(X), len(E)))
    say("узлы N_n = 3*8^n + 4*2^n + 1, рёбра E_n = 20*8^n + 4*2^n: проверено перебором для n = 0..6")
    say("   n, клеток, узлов, рёбер:", res["counts"])
    G, reps = sign_flip_group(4)
    for n in range(1, 5):
        X, E, _, _ = build_graph(V, n)
        A = adjacency(len(X), E)
        perms = node_perms(X, G)
        w = full_spectrum(block_spectrum(-A, perms, reps))
        if n <= 3:
            assert np.abs(w - np.linalg.eigvalsh(-A.toarray())).max() < 1e-10
        res["H"][n], res["L"][n] = w, full_spectrum(block_spectrum(laplacian(A), perms, reps))
        lv, mu = levels(w)
        big = mu > 8                                       # 8 = largest irrep of the symmetry group B4
        res["fam"][n] = dict(N=len(w), fam=sorted((int(a), int(b)) for a, b in Counter(mu[big]).items()),
                             frac=float(mu[big].sum() / len(w)),
                             zero=int(mu[np.abs(lv) < 1e-9].sum()), two=int(mu[np.abs(lv - 2) < 1e-9].sum()))
        say(f"   n={n}: {len(w)} состояний, зона [{w[0]:.4f}, {w[-1]:.4f}], уровней {len(lv)};"
            f" кратность E=0: {res['fam'][n]['zero']}, E=2: {res['fam'][n]['two']};"
            f" семейства (кратность, число уровней) {res['fam'][n]['fam']}, доля {res['fam'][n]['frac']:.4f}")
        if n >= 2:
            Xr, Psi = ring_states(n, 4)
            assert abs(A @ Psi).max() == 0 and abs(Psi).sum(1).max() == 1 and Psi.shape[1] == 3 * 8 ** (n - 1)
    deg = np.asarray(A.sum(1)).ravel().astype(int)
    res["degrees"] = sorted((int(a), int(b)) for a, b in Counter(deg).items())
    say(f"   степени узлов (n = 4): {res['degrees']}")
    say("   кольцевые состояния E = 0: по 3 на под-фрактал поколения 1, проверено точно для n = 2..4")
    lam = res["L"][4]
    res["ds_N"], res["ds_P"] = ds_counting(lam, 8), ds_return(lam)
    res["taus"] = np.array([res["L"][n][1] / res["L"][n + 1][1] for n in range(1, 4)])
    T, Td = dtn_tower(4, N_SCHUR_4D), dtn_tower(4, N_SCHUR_4D, doubled=True)
    direct = [corner_resistance(V, signed_perms(4), 4, opposite=o) for o in (False, True)]
    assert np.abs(T[4, :2] - direct).max() < 1e-9
    seq, seqd = rho_sequences(T), rho_sequences(Td)
    ext = np.array([aitken(q[:, k]) for q in (seq, seqd) for k in range(3)])   # x^2-y^2 has not settled yet
    rho = ext.mean()
    res.update(T=T, Td=Td, seq=seq, seqd=seqd, rho_ext=ext, rho=rho, rho_err=np.ptp(ext) / 2,
               ds=2 * np.log(8) / np.log(8 * rho), dw=np.log2(8 * rho))
    res["ds_err"] = 2 * np.log(8) / np.log(8 * rho) ** 2 / rho * res["rho_err"]
    say(f"   d_s по спектру L (n = 4, грубо): N(lambda): {res['ds_N'][0]:.2f} +- {res['ds_N'][1]:.2f};"
        f" P(t): {res['ds_P'][0]:.2f} +- {res['ds_P'][1]:.2f}; lambda_1(n)/lambda_1(n+1): {np.round(res['taus'], 3)}")
    say("   оценки rho по поколениям [соседние углы, противоположные, энергия x, энергия x^2-y^2]:")
    for row in seq[-3:]:
        say("     ", np.round(row, 5))
    say("   при удвоенном перескоке на общих рёбрах:", np.round(seqd[-1], 5))
    say(f"   экстраполяции Эйткена: {np.round(ext, 5)}")
    say(f"   rho = {rho:.4f} +- {res['rho_err']:.4f};  d_s = {res['ds']:.4f} +- {res['ds_err']:.4f};"
        f"  d_w = {res['dw']:.4f};  d_f = 3")
    return res


# ---------------------------------------------------------------- figures (charts)

def fig_dimension_check(p, ra, rb):
    """N(lambda) on log-log axes for the two known fractals and for the flake."""
    fig, axes = p.subplots(1, 3, figsize=(13.2, 4.4))
    cases = [("Салфетка Серпинского", ra["салфетка"]["lam"], ra["салфетка"]["ds_exact"], "теория: $d_s$ = 1,365"),
             ("Тетраэдр Серпинского", ra["тетраэдр"]["lam"], ra["тетраэдр"]["ds_exact"], "теория: $d_s$ = 1,547"),
             ("Октаэдрическая снежинка", rb["L"][NQ], rb["ds"], f"из сопротивления: $d_s$ = {ru(rb['ds'])}")]
    for ax, (title, lam, ds, label) in zip(axes, cases):
        x, N = counting_function(lam)
        ax.step(x, N, where="post", color=BLUE, lw=1.6)
        sel = (N >= 5) & (N <= len(lam) / 6)
        c = np.exp(np.mean(np.log(N[sel]) - ds / 2 * np.log(x[sel])))
        xs = np.array([x[0], x[-1]])
        ax.plot(xs, 4 * c * xs ** (ds / 2), color=INK2, lw=1.2)
        ax.text(0.04, 0.95, f"серая прямая: наклон $d_s/2$,\n{label}", color=INK2, fontsize=9.5, va="top",
                transform=ax.transAxes)
        ax.text(0.97, 0.36, "синяя лестница:\nрасчёт", color=BLUE, ha="right", fontsize=9.5, transform=ax.transAxes)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{title}, {len(lam)} узлов")
        ax.set_xlabel("λ — собственное значение лапласиана L")
    axes[0].set_ylabel("N(λ): число состояний ниже λ")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "q_check_dimension.png"))
    p.close(fig)


def fig_resistance(p, ra, rb, re_):
    """Corner resistance by generation and the convergence of the scale factor rho."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    fig, axes = p.subplots(1, 3, figsize=(14.6, 4.7), gridspec_kw=dict(width_ratios=[1.1, 1, 1]))
    ax = axes[0]
    lines = [("салфетка: ×5/3 за поколение", [float(x) for x in ra["салфетка"]["R"]], BLUE),
             ("тетраэдр: ×3/2 за поколение", [float(x) for x in ra["тетраэдр"]["R"]], ORANGE),
             ("снежинка 3D: стремится к пределу", rb["T"][:, 1], AQUA),
             ("фрактал 4D: стремится к пределу", re_["T"][:, 1], VIOLET)]
    for label, R, col in lines:
        ax.plot(range(len(R)), R, "-o", color=col, ms=4.5)
        ax.text(len(R) - 1 + 0.25, R[-1], label, color=INK, fontsize=9.3, va="center")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([0.3, 0.5, 1, 2, 5]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: ru(v, 1)))
    ax.set_xlim(-0.3, 17.5)
    ax.set_xticks(range(0, 10))
    ax.set_xlabel("поколение n")
    ax.set_ylabel("сопротивление между двумя углами")
    ax.set_title("Сопротивление «от угла до угла»")
    names = ["соседние углы", "противоположные углы", "энергия поля x", "энергия поля x² − y²"]
    for ax, r, title, first, lim, ref in [(axes[1], rb, "Снежинка 3D: множитель ρ", 7, (0.7933, 0.7947), 2 ** (-1 / 3)),
                                          (axes[2], re_, "Фрактал 4D: множитель ρ", 5, (0.7045, 0.7122), None)]:
        gens = np.arange(2, 2 + len(r["seq"]))
        keep = gens >= first
        start = r["seq"][keep][0]
        ypos = start.copy()                                 # keep the direct labels apart
        order = np.argsort(start)
        for a, b in zip(order[:-1], order[1:]):
            ypos[b] = max(ypos[b], ypos[a] + 0.055 * (lim[1] - lim[0]))
        for k, (nm, col) in enumerate(zip(names, [BLUE, ORANGE, AQUA, YELLOW])):
            ax.plot(gens[keep], r["seq"][keep, k], "-o", color=col, ms=4.5)
            ax.text(first - 0.12, ypos[k], nm, color=INK, fontsize=9.2, ha="right", va="center")
        ax.axhline(r["rho"], color=INK, lw=1)
        ax.text(gens[-1] + 0.12, r["rho"], f"ρ = {ru(r['rho'], 5 if ref else 4)}", color=INK, fontsize=9.5, va="bottom")
        if ref:
            ax.axhline(ref, color="#9a9a9a", lw=1)
            ax.text(gens[-1] + 0.12, ref, "$2^{-1/3}$ = 0,79370", color=INK2, fontsize=9, va="top")
        ax.set_ylim(*lim)
        ax.set_xlim(first - 3.5, gens[-1] + 1.3)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: ru(v, 4)))
        ax.set_xticks(gens[keep])
        ax.set_xlabel("поколение n")
        ax.set_title(title)
    axes[1].set_ylabel("оценка ρ по поколениям n−2, n−1, n")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "q_resistance.png"))
    p.close(fig)


def fig_spectrum(p, w, title, path, tall=3, bin_width=0.1, marks=()):
    """Density of states (ordinary and highly degenerate levels stacked) and its integral.

    The len(marks) tallest bars are cut off at the top and annotated instead."""
    lv, mu = levels(w)
    big = mu > tall
    fig, (a1, a2) = p.subplots(2, 1, figsize=(11.5, 7.4), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1]))
    bins = np.arange(np.floor(w[0]) - bin_width / 2, np.ceil(w[-1]) + bin_width, bin_width)
    h0, _ = np.histogram(lv[~big], bins, weights=mu[~big])
    h1, _ = np.histogram(lv[big], bins, weights=mu[big])
    ymax = 1.08 * np.sort(h0 + h1)[-(len(marks) + 1)]
    a1.bar(bins[:-1], h0, width=bin_width * 0.82, align="edge", color=BLUE, label="обычные состояния")
    a1.bar(bins[:-1], h1, width=bin_width * 0.82, align="edge", color=ORANGE, bottom=h0 + ymax * 0.004,
           label="запертые состояния (сильно вырожденные уровни)")
    a1.set_ylim(0, ymax)
    a1.set_ylabel(f"состояний в окне шириной {ru(bin_width, 1)}")
    a1.set_title(title)
    a1.legend(loc="upper left", fontsize=9.5)
    for E, text, dx in marks:
        a1.annotate(text, xy=(E, ymax * 0.985), xytext=(E + dx, ymax * 0.8), fontsize=9, color=INK,
                    ha="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    a2.step(np.r_[lv, lv[-1]], np.r_[0, np.cumsum(mu)] / len(w), where="post", color=BLUE)
    a2.step(np.r_[lv, lv[-1]], np.r_[0, np.cumsum(mu * big)] / len(w), where="post", color=ORANGE)
    a2.text(lv[-1] + 0.15, 1.0, "все", color=INK, va="center", fontsize=9.5)
    a2.text(lv[-1] + 0.15, (mu * big).sum() / len(w), "запертые", color=INK, va="center", fontsize=9.5)
    a2.set_xlim(bins[0], bins[-1] + 1.3)
    a2.set_ylabel("доля состояний ниже E")
    a2.set_xlabel("энергия E (в единицах перескока t)")
    a2.set_title("Интегральная плотность состояний: ступеньки — вырожденные уровни")
    fig.tight_layout()
    fig.savefig(path)
    p.close(fig)


def fig_levels(p, rb):
    """Bar-code of the spectrum by generation: inherited degenerate levels in colour."""
    fig, ax = p.subplots(figsize=(12.5, 5.4))
    cols = [BLUE, ORANGE, AQUA, YELLOW, "#ee7fac"]
    for n in range(1, NQ + 1):
        lv, mu = levels(rb["H"][n])
        ax.vlines(lv, n - 0.36, n + 0.36, color="#c9c9c9", lw=0.4)
        if n >= 2:
            for g in range(n - 1, 0, -1):                  # family g: one state per generation-g sub-flake
                sel = mu == 6 ** (n - g) if n >= 4 or g > 1 else np.abs(lv) < 1e-9
                ax.vlines(lv[sel], n - 0.36, n + 0.36, color=cols[g - 1], lw=[1.6, 1.3, 0.9, 0.55, 0.3][g - 1])
    for g, col in enumerate(cols, 1):
        cnt = dict(rb["families"][NQ]["fam"]).get(6 ** (NQ - g), 0)
        ax.plot([], [], color=col, lw=3, label=f"заперты в под-снежинке поколения {g}: {cnt} ур.")
    ax.plot([], [], color="#c9c9c9", lw=3, label="остальные уровни")
    ax.set_yticks(range(1, NQ + 1))
    ax.set_ylim(0.4, NQ + 2.2)
    ax.set_ylabel("поколение n")
    ax.set_xlabel("энергия E (в единицах перескока t)")
    ax.set_title("Самоподобие спектра: уровень, появившись, остаётся во всех следующих поколениях")
    ax.legend(loc="upper center", ncol=3, fontsize=9.2)
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "q_levels.png"))
    p.close(fig)


def fig_decimation(p, ra, zf):
    """Is there a generation-independent map from the spectrum of n+1 to that of n?"""
    fig, axes = p.subplots(1, 2, figsize=(12.2, 4.6))
    shades = ["#b6d5f8", "#6aabf1", "#257de0", "#0e3d7e"]
    for ax, spec, gens, K, title in [
            (axes[0], ra["салфетка"]["z"], range(4, 8), 60, "Салфетка Серпинского: точки ложатся на одну прямую"),
            (axes[1], zf, range(2, NQ - 1), 60, "Снежинка: точки не ложатся ни на какую кривую")]:
        for n, col in zip(gens, shades):
            k = np.arange(1, min(K, len(spec[n]) - 1))
            ax.plot(spec[n + 1][k], spec[n][k] / spec[n + 1][k], "o", color=col, ms=4.5, label=f"n = {n} → {n + 1}")
        ax.set_xscale("log")
        ax.set_xlabel("z — уровень поколения n+1 (60 нижних уровней, k-й делится на k-й)")
        ax.set_title(title, fontsize=11)
        ax.legend(title="поколения", fontsize=9, loc="lower left")
    x = np.geomspace(2e-5, 0.3, 100)
    axes[0].plot(x, 5 - 4 * x, color=INK2, lw=1.2, zorder=0)
    axes[0].text(0.012, 4.97, "теория: 5 − 4z", color=INK2, fontsize=9.5, va="bottom")
    axes[0].set_ylabel("уровень поколения n / уровень поколения n+1")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "q_decimation.png"))
    p.close(fig)


def fig_ring(p):
    """The four-node zero-energy states of the generation-2 flake, one sub-flake highlighted."""
    V = cross(3)
    X, E, _, _ = build_graph(V, 2)
    _, Psi = ring_states(2)
    P, _ = look_at((0.50, -0.78, 0.38))
    xy = X @ P.T
    amp = np.asarray(Psi.sum(1)).ravel()
    top = np.abs(X - np.array([0, 0, 2])).sum(1) <= 2       # the sub-flake around +e3
    ring = np.flatnonzero(top & (amp != 0))
    fig, ax = p.subplots(figsize=(8.2, 7.6))
    for a, b in E:
        inside = top[a] and top[b]
        ax.plot(*xy[[a, b]].T, color="#7d7d7d" if inside else "#dcdcdc", lw=1.0 if inside else 0.6,
                zorder=2 if inside else 1)
    ax.scatter(*xy[amp == 0].T, s=9, color="#9a9a9a", zorder=3, label="узел, где этих состояний нет")
    for sign, col, label in [(1, BLUE, "амплитуда +1"), (-1, ORANGE, "амплитуда −1")]:
        rest = (amp == sign) & ~top
        ax.scatter(*xy[rest].T, s=42, color=col, edgecolor="white", linewidth=1.0, zorder=4)
        mine = ring[amp[ring] == sign]
        ax.scatter(*xy[mine].T, s=150, color=col, edgecolor="white", linewidth=1.6, zorder=6, label=label)
        for k in mine:
            ax.text(*xy[k], "+" if sign > 0 else "−", color="white", ha="center", va="center_baseline",
                    fontsize=11, fontweight="bold", zorder=7)
    c = xy[ring].mean(0)
    loop = ring[np.argsort(np.arctan2(*(xy[ring] - c).T[::-1]))]
    ax.plot(*xy[np.r_[loop, loop[:1]]].T, color=INK, lw=1.3, zorder=5)
    ax.annotate("одно запертое состояние:\nэлектрон только на этих 4 узлах,\nзнаки чередуются", xy=xy[loop[0]],
                xytext=(xy[:, 0].max() * 0.42, xy[:, 1].max() * 0.93), fontsize=10, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.9))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Запертые состояния E = 0: по одному на каждую под-снежинку\n"
                 "(снежинка поколения 2, выделена верхняя под-снежинка)", fontsize=11.5)
    ax.legend(loc="lower left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "q_ring_states.png"))
    p.close(fig)


def fig_wave_dimension(p, rd):
    """Sum of squared box masses against box size: the slope is the correlation dimension D2."""
    fig, axes = p.subplots(1, 2, figsize=(12.2, 4.7))
    show = [("chaos", "игра в хаос", INK2), ("ldos_f", "LDOS на уровне Ферми", BLUE),
            ("mid", "одно состояние, E = −3,01", ORANGE), ("ground", "основное состояние", AQUA)]
    for ax, col_idx, key2, title in [(axes[0], 0, "D2_3d", "В объёме (3D), ящики — под-снежинки"),
                                     (axes[1], 1, "D2_2d", "В тени на шестиугольник")]:
        for k, label, col in show:
            t = rd["tables"][k][col_idx]
            ax.plot(t[:, 0], t[:, 2], "-o", color=col, ms=4.5, label=f"{label}: D₂ = {ru(rd['dims'][k][key2], 2)}")
        ax.axvspan(2, 16, color="#f2f2f2", zorder=0)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("размер ящика (в шагах решётки)")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=9.3, title="наклон в серой полосе")
    axes[0].set_ylabel("сумма квадратов долей плотности по ящикам")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "q_wave_dimension.png"))
    p.close(fig)


def normalised_spectra_flake(nmax):
    """Spectra of the random-walk Laplacian 1 - D^-1/2 A D^-1/2 of the flake, n = 1..nmax."""
    G, reps = oh_irreps()
    out = {}
    for n in range(1, nmax + 1):
        X, E, _, _ = build_graph(cross(3), n)
        A = adjacency(len(X), E)
        Dm = sp.diags(np.asarray(A.sum(1)).ravel() ** -0.5)
        out[n] = full_spectrum(block_spectrum((sp.identity(len(X)) - Dm @ A @ Dm).tocsr(), node_perms(X, G), reps))
    return out


# ---------------------------------------------------------------- main

def main(sections="abcde"):
    t0 = time.time()
    os.makedirs(FIG, exist_ok=True)
    p = plt()
    ra = section_a() if "a" in sections else None
    need_b = any(c in sections for c in "bcd")
    rb = section_b(laplacian_spectra_flake(NQ)) if need_b else None
    rc = section_c(rb) if any(c in sections for c in "cd") else None
    rd = section_d(rb, rc) if "d" in sections else None
    re_ = section_e() if "e" in sections else None
    if rb:
        zf = normalised_spectra_flake(NQ - 1)
        say("\nпоиск спектральной децимации у снежинки: отношения z_k(n)/z_k(n+1), k = 1 и k = 7:")
        for n in range(2, NQ - 1):
            say(f"   n={n}->{n + 1}: z_1(n+1) = {zf[n + 1][1]:.5f}, отношение {zf[n][1] / zf[n + 1][1]:.4f};"
                f"   z_7(n+1) = {zf[n + 1][7]:.5f}, отношение {zf[n][7] / zf[n + 1][7]:.4f}")
        fig_spectrum(p, rb["H"][NQ], "Спектр электрона на октаэдрической снежинке, "
                     f"поколение {NQ} ({len(rb['H'][NQ])} состояний)", os.path.join(FIG, "q_spectrum.png"),
                     marks=[(0.0, f"уровень E = 0:\n{6 ** (NQ - 1)} состояний\n(столбик обрезан)", -1.6)])
        fig_levels(p, rb)
        fig_ring(p)
        if ra:
            fig_decimation(p, ra, zf)
            fig_dimension_check(p, ra, rb)
        if ra and re_:
            fig_resistance(p, ra, rb, re_)
    if rd:
        fig_wave_dimension(p, rd)
    if re_:
        fig_spectrum(p, re_["H"][4], "Спектр электрона на 4D-фрактале 16-ячейника, "
                     f"поколение 4 ({len(re_['H'][4])} состояний)", os.path.join(FIG, "q_4d_spectrum.png"), tall=8,
                     marks=[(0.0, f"E = 0: {3 * 8 ** 3} состояний\n(столбик обрезан)", -2.6),
                            (2.0, f"E = 2: {3 * 8 ** 3} состояний\n(столбик обрезан)", 2.4)])
    say(f"\nготово за {time.time() - t0:.0f} с; картинки в {FIG}/q_*.png")
    return dict(a=ra, b=rb, c=rc, d=rd, e=re_)


if __name__ == "__main__":
    main("".join(sys.argv[1:]) or "abcde")
