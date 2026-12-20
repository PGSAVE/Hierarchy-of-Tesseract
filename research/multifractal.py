"""Multifractal spectrum of the hexagon chaos game of main.rs, with independent checks.

The measure mu is the law of  X = sum_{k>=1} 2^-k v_k,  v_k independent and uniform on the
six vertices of a regular hexagon.  In lattice coordinates (a, b) <-> a*u + b*u' of the
triangular lattice L (u = (1, 0), u' = (1/2, sqrt3/2)) the vertices are HEX below.

Everything is computed from scratch (no import of chaos.py); `compare_with_journal()` at the
very end cross-checks two numbers against chaos.py.

    python research/multifractal.py           # all numbers and both figures, about 4 minutes
    python research/multifractal.py --deep    # octagon quadrature down to 2^-17 instead of 2^-16 (+12 min)

Three levels of confidence are kept apart in the printed report:
    [proved]  a complete argument exists (see research/note_draft.md),
    [exact]   finite exact integer arithmetic,
    [numeric] floating-point estimate with a stated error.
"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"    # BLAS stays single-threaded;
# the only parallel part is the octagon quadrature (two worker processes), so at most 2 cores are busy
import itertools
import math
import sys
import time
from math import comb

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
HEX = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]
LOG2_6 = math.log2(6)
LN2 = math.log(2)
T0 = time.time()


def say(*a):
    print(*a, flush=True)


def section(title):
    say(f"\n== {title}   [t = {time.time() - T0:.0f} s]")


# ====================================================================== generic exact tools

def cross(d):
    """+-e_i in Z^d as integer tuples (d = 3: octahedron, d = 4: 16-cell)."""
    e = np.eye(d, dtype=int)
    return [tuple(int(x) for x in r) for r in np.concatenate([e, -e])]


def demihypercube(d):
    """Sign vectors in {+-1}^d with an even number of minus signs (every other hypercube vertex)."""
    return [s for s in itertools.product((1, -1), repeat=d) if np.prod(s) == 1]


def level_points(digits, n):
    """All integer points S_n = sum_{k<=n} 2^(n-k) v_k, one row per address (len(digits)**n rows)."""
    V = np.asarray(digits, np.int64)
    P = np.zeros((1, V.shape[1]), np.int64)
    for _ in range(n):
        P = (2 * P[:, None, :] + V[None]).reshape(-1, V.shape[1])
    return P


def row_keys(P):
    """Injective integer key for each integer row of P."""
    P = P - P.min(0)
    base = int(P.max()) + 1
    key = np.zeros(len(P), np.int64)
    for j in range(P.shape[1]):
        key = key * base + P[:, j]
    return key


def hex_norm(a, b):
    """Hexagonal norm on L: the index of the lattice hexagon ("ring") through (a, b)."""
    return np.maximum(np.maximum(np.abs(a), np.abs(b)), np.abs(a + b))


def level_counts(n, dtype=np.int32):
    """Exact multiplicities c_n(x) = #{addresses with S_n = x} on the whole hexagon, by convolution.

    S_n = 2 S_{n-1} + v_n.  Returns (c, R): c[a + R, b + R] with R = 2^n - 1."""
    c = np.ones((1, 1), dtype)
    R = 0
    for _ in range(n):
        R2 = 2 * R + 1
        new = np.zeros((2 * R2 + 1, 2 * R2 + 1), dtype)
        for da, db in HEX:
            new[1 + da: 2 + da + 4 * R: 2, 1 + db: 2 + db + 4 * R: 2] += c
        c, R = new, R2
    return c, R


def counts_generic(digits, n):
    """Level-n multiplicities for any integer digit list (repeats = weights); dict {point: count}."""
    c = {(0,) * len(digits[0]): 1}
    for _ in range(n):
        new = {}
        for p, m in c.items():
            for v in digits:
                t = tuple(2 * x + y for x, y in zip(p, v))
                new[t] = new.get(t, 0) + m
        c = new
    return c


def int_matpow_00(T, n):
    """Exact (T^n)[0][0] for a square matrix of Python ints (row vector iteration)."""
    row = [1] + [0] * (len(T) - 1)
    for _ in range(n):
        row = [sum(row[i] * T[i][j] for i in range(len(T)) if row[i]) for j in range(len(T))]
    return row[0]


# ====================================================================== A. journal claims 1-4

def check_shadow(nmax=8):
    """Claim 1: 6^n distinct points of the octahedron flake; their shadow along (1,1,1) is c_n."""
    say("-- claim 1: octahedron flake and its shadow  [exact]")
    for n in range(1, nmax + 1):
        P = level_points(cross(3), n)
        distinct = len(np.unique(row_keys(P)))
        # P e1 = (1,0), P e2 = (-1,1), P e3 = (0,-1): three unit vectors of L at 120 degrees
        a, b = P[:, 0] - P[:, 1], P[:, 1] - P[:, 2]
        c, R = level_counts(n)
        shadow = np.bincount((a + R) * (2 * R + 1) + (b + R), minlength=(2 * R + 1) ** 2)
        same = np.array_equal(shadow.reshape(2 * R + 1, -1), c)
        say(f"   n={n}: distinct 3D points {distinct} = 6^n: {distinct == 6 ** n};"
            f"  shadow multiplicities = c_n: {same}")
        assert distinct == 6 ** n and same
    P = level_points(cross(4), 6)
    d4 = len(np.unique(row_keys(P)))
    say(f"   16-cell, n=6: distinct 4D points {d4} = 8^6: {d4 == 8 ** 6}")
    # generation-1 pieces touch along edges: the small octahedra at e1/2 and e2/2 share two vertices
    v1 = {tuple(np.add(cross(3)[0], w)) for w in cross(3)}
    v2 = {tuple(np.add(cross(3)[1], w)) for w in cross(3)}
    shared = sorted(tuple(int(x) for x in v) for v in v1 & v2)
    say(f"   generation-1 pieces at e1/2 and e2/2 share the vertices {shared} / 2  -> a common edge")


def check_xor(d, n):
    """Claim 2: with vertices = every other vertex of the d-cube, the level-n points are the graph
    of B_d = B_1 xor ... xor B_(d-1) on integers (binary digits b = (1 - sigma)/2), each (B_1..B_(d-1)) once."""
    T = level_points(demihypercube(d), n)          # T_j = sum_k 2^(n-k) sigma_jk, an odd integer
    B = (2 ** n - 1 - T) // 2
    graph = np.array_equal(B[:, -1], np.bitwise_xor.reduce(B[:, :-1], axis=1))
    onto = len(np.unique(row_keys(B[:, :-1]))) == len(B) == 2 ** (n * (d - 1))
    say(f"   d={d}, level {n}: {len(B)} points; last = xor of the others: {graph};"
        f"  shadow hits each of the 2^{n * (d - 1)} dyadic cells once: {onto}")
    assert graph and onto


def check_hadamard():
    """In 4D the cross-polytope +-e_i is the demitesseract: H(+-e_i) are the even sign vectors."""
    H = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]])
    assert np.array_equal(H @ H.T, 4 * np.eye(4, dtype=int))
    img = {tuple(int(x) for x in H @ np.array(v)) for v in cross(4)}
    ok = img == set(demihypercube(4))
    say(f"   Hadamard matrix maps +-e_i onto the 8 even-sign vertices of the tesseract: {ok}")
    assert ok


def xor_automaton(dirs, steps):
    """XOR-of-neighbours cellular automaton on Z^d started from one cell; state after `steps` steps."""
    d, R = len(dirs[0]), steps
    a = np.zeros((2 * R + 1,) * d, np.bool_)
    a[(R,) * d] = True
    for _ in range(steps):
        new = np.zeros_like(a)
        for v in dirs:
            src = tuple(slice(max(0, -x), a.shape[0] - max(0, x)) for x in v)
            dst = tuple(slice(max(0, x), a.shape[0] - max(0, -x)) for x in v)
            new[dst] ^= a[src]
        a = new
    return a


def check_xor_automaton():
    """Remark: the XOR-of-6-neighbours automaton at time 2^n - 1 is the level-n flake (3D) and
    c_n mod 2 (2D); c_n mod 2 is simply the indicator of the odd lattice hexagons."""
    say("-- remark: XOR cellular automaton  [exact]")
    for n in range(1, 6):
        R = 2 ** n - 1
        a = xor_automaton(cross(3), R)
        P = level_points(cross(3), n) + R
        b = np.zeros_like(a)
        b[P[:, 0], P[:, 1], P[:, 2]] = True
        assert np.array_equal(a, b)
    say("   3D: state at time 2^n - 1 = set of level-n points of the flake, n = 1..5: True")
    for n in range(1, 9):
        c, R = level_counts(n)
        a = xor_automaton(HEX, R)
        g = np.arange(-R, R + 1)
        rings = (hex_norm(g[:, None], g[None, :]) % 2 == 1) & (hex_norm(g[:, None], g[None, :]) <= R)
        assert np.array_equal(a, (c & 1).astype(bool)) and np.array_equal(a, rings)
    say("   2D: state at time 2^n - 1 = c_n mod 2 = indicator of odd rings (hex norm odd), n = 1..8: True")
    say("       (number of odd cells = 6 * 4^(n-1); no fractal pattern at these times)")


def fourier_cartesian(vertices, xi, K):
    """mu^(xi) = prod_{k=1..K} mean_v exp(i xi.v / 2^k), plain floating point in the plane."""
    out = 1.0 + 0j
    for k in range(1, K + 1):
        out *= np.exp(1j * (np.asarray(vertices) @ xi) / 2.0 ** k).mean()
    return out


def check_fourier():
    """Claim 3: |mu^(2 pi 2^n G)| does not depend on n for G in the dual lattice."""
    say("-- claim 3: Fourier transform on the dual lattice  [proved; numbers numeric]")
    ang = np.pi / 3 * np.arange(6)
    V = np.stack([np.cos(ang), np.sin(ang)], 1)
    b1, b2 = np.array([1, -1 / np.sqrt(3)]), np.array([0, 2 / np.sqrt(3)])
    assert np.allclose(V @ b1, np.round(V @ b1)) and np.allclose(V @ b2, np.round(V @ b2))
    out = {}
    for name, g in [("b1", (1, 0)), ("b1+b2", (1, 1)), ("2b1+b2", (2, 1)), ("3b1", (3, 0))]:
        G = g[0] * b1 + g[1] * b2
        vals = [abs(fourier_cartesian(V, 2 * np.pi * 2 ** n * G, n + 60)) for n in range(0, 13, 3)]
        # the same number from integer phases: prod_j mean_v exp(2 pi i (G.v) / 2^j), no n in it
        m = [g[0] * a + g[1] * b for a, b in HEX]
        closed = abs(np.prod([np.mean(np.exp(2j * np.pi * np.array(m) / 2.0 ** j)) for j in range(1, 60)]))
        out[name] = closed
        say(f"   G = {name:7s} n = 0,3,..,12: " + " ".join(f"{v:.9f}" for v in vals) + f"   closed product {closed:.9f}")
        assert max(abs(v - closed) for v in vals) < 1e-9
    return out


def pair_matrix(radius):
    """2-copy difference matrix of the hexagon on ALL lattice states s with hex norm <= radius:
    T[s][t] = #{(v, v') : 2s + v - v' = t}."""
    states = [(a, b) for a in range(-radius, radius + 1) for b in range(-radius, radius + 1)
              if hex_norm(a, b) <= radius]
    idx = {s: i for i, s in enumerate(states)}
    T = np.zeros((len(states), len(states)), np.int64)
    for s in states:
        for v in HEX:
            for w in HEX:
                t = (2 * s[0] + v[0] - w[0], 2 * s[1] + v[1] - w[1])
                if t in idx:
                    T[idx[s], idx[t]] += 1
    return T, states


def check_d2():
    """Claim 4: D2 = log2(9 - 3 sqrt3); lower and upper bounds have the same spectral radius."""
    say("-- claim 4: correlation dimension  [proved + exact]")
    target = 6 + 2 * math.sqrt(3)
    for radius in (1, 2, 3, 4):
        T, states = pair_matrix(radius)
        ev = np.linalg.eigvals(T.astype(float))
        rho = max(abs(ev))
        say(f"   all states with hex norm <= {radius}: {len(states):2d} states, spectral radius {rho:.12f}"
            f"  (6 + 2 sqrt3 = {target:.12f})")
        assert abs(rho - target) < 1e-9
        if radius == 2:
            vals = sorted(np.round(ev.real, 6), reverse=True)
            say("       eigenvalues (19 states): " + " ".join(f"{x:g}" for x in vals))
    # exact pair counts against the matrices: return class (lower bound) and all of norm <= 2 (upper)
    T19, st19 = pair_matrix(2)
    zero = st19.index((0, 0))
    M2 = [[6, 12], [1, 6]]
    ok_lo = ok_hi = True
    row = np.zeros(len(st19), dtype=object)
    row[zero] = 1
    T19o = T19.astype(object)
    for n in range(1, 11):
        c, R = level_counts(n, np.int64)
        row = row.dot(T19o)
        same = int((c * c).sum())
        ok_lo &= same == int_matpow_00(M2, n)
        near = 0
        for a, b in st19:                      # pairs with S_n - S'_n = (a, b)
            x0, x1 = max(0, a), c.shape[0] + min(0, a)
            y0, y1 = max(0, b), c.shape[1] + min(0, b)
            near += int((c[x0:x1, y0:y1] * c[x0 - a:x1 - a, y0 - b:y1 - b]).sum())
        ok_hi &= near == int(row.sum())
    say(f"   #pairs with S_n = S'_n equals ([[6,12],[1,6]]^n)_00 for n = 1..10: {ok_lo}")
    say(f"   #pairs with hex norm(S_n - S'_n) <= 2 equals the 19-state matrix count for n = 1..10: {ok_hi}")
    assert ok_lo and ok_hi
    lam = (3 + math.sqrt(3)) / 18
    say(f"   lambda = (3 + sqrt3)/18 = {lam:.12f},  D2 = log2(9 - 3 sqrt3) = {math.log2(9 - 3 * math.sqrt(3)):.12f}")


# ====================================================================== B. exact level-n counts

def refine(c):
    """One step S -> 2S + v on the rhombus 0 <= a, b <= N (lattice coordinates), for any start.

    Points of 2L get 0; the midpoint of a lattice edge {y, y'} gets c(y) + c(y')."""
    N = c.shape[0] - 1
    new = np.zeros((2 * N + 1, 2 * N + 1), c.dtype)
    new[1::2, 0::2] = c[:-1, :] + c[1:, :]
    new[0::2, 1::2] = c[:, :-1] + c[:, 1:]
    new[1::2, 1::2] = c[1:, :-1] + c[:-1, 1:]
    return new


def rhombus_histograms(nmax, rows=1024):
    """Exact value histograms for levels 1..nmax from two fields on the rhombus spanned by T0 = (0, u, u').

    delta: c_0 = 1 at the origin (the measure itself on the sextant T0);
    edge:  c_0 = 1 at u and u' (vector (0,1,1) on T0);  ones = delta + edge (vector (1,1,1)).
    Returns {"pts": {n: h}, "delta": {n: h}, "edge": {n: h}, "ones": {n: h}} where
    pts[n][v]   = #{x in the whole hexagon : c_n(x) = v},
    other[n][s] = #{level-n triangles T inside T0 : sum of the field over the 3 vertices of T = s}."""
    cd = np.zeros((2, 2), np.uint16)
    ce = np.zeros((2, 2), np.uint16)
    cd[0, 0] = 1
    ce[1, 0] = ce[0, 1] = 1
    out = {"pts": {}, "delta": {}, "edge": {}, "ones": {}}
    for n in range(1, nmax + 1):
        cd, ce = refine(cd), refine(ce)
        N = 2 ** n
        size = 3 * N + 2
        hp = np.zeros(N + 1, np.int64)
        hd, he, hs = (np.zeros(size, np.int64) for _ in range(3))
        for a0 in range(0, N, rows):
            a1 = min(N, a0 + rows)
            # sextant a >= 1, b >= 0 (six rotated copies tile the hexagon minus the origin)
            hp += np.bincount(cd[a0 + 1:a1 + 1].ravel(), minlength=N + 1)[:N + 1]
            bd, be = cd[a0:a1 + 1].astype(np.uint32), ce[a0:a1 + 1].astype(np.uint32)
            for up in (True, False):
                if up:      # triangle (a,b), (a+1,b), (a,b+1)
                    sd = bd[:-1, :-1] + bd[1:, :-1] + bd[:-1, 1:]
                    se = be[:-1, :-1] + be[1:, :-1] + be[:-1, 1:]
                else:       # triangle (a+1,b), (a,b+1), (a+1,b+1)
                    sd = bd[1:, :-1] + bd[:-1, 1:] + bd[1:, 1:]
                    se = be[1:, :-1] + be[:-1, 1:] + be[1:, 1:]
                hd += np.bincount(sd.ravel(), minlength=size)[:size]
                he += np.bincount(se.ravel(), minlength=size)[:size]
                hs += np.bincount((sd + se).ravel(), minlength=size)[:size]
        # delta vanishes on the far half T0' of the rhombus; edge is mirror-symmetric in the line u u'
        hp[0] = hd[0] = 0
        assert he[0] == 0 and not (he % 2).any()
        out["pts"][n] = 6 * hp
        out["delta"][n] = hd
        out["edge"][n] = he // 2
        out["ones"][n] = hs - he // 2
        for key in ("delta", "edge", "ones"):
            assert out[key][n].sum() == 4 ** n and out[key][n].min() >= 0
    return out


def hist_moment(h, q):
    """Exact sum_v h[v] v^q (Python integers)."""
    return sum(int(m) * int(v) ** q for v, m in enumerate(h) if m)


def stern(m):
    """Stern's diatomic sequence s(m): s(0)=0, s(1)=1, s(2k)=s(k), s(2k+1)=s(k)+s(k+1)."""
    a, b = 1, 0
    while m:
        if m & 1:
            b += a
        else:
            a += b
        m >>= 1
    return b


def check_counts(H, nconv=12):
    """Part B checks: totals, supports, second moments, two independent algorithms, extreme values."""
    say("-- exact multiplicities c_n  [exact]")
    M2 = [[6, 12], [1, 6]]
    say("    n   sum c_n = 6^n   #support = 9*4^(n-1) - 3*2^(n-1)   sum c_n^2 = a(n)        max c_n  #argmax  #{c_n = 1}")
    for n in sorted(H["pts"]):
        h = H["pts"][n]
        tot, sq, supp = hist_moment(h, 1), hist_moment(h, 2), int(h.sum())
        vmax = int(np.nonzero(h)[0].max())
        ok = (tot == 6 ** n, supp == 9 * 4 ** (n - 1) - 3 * 2 ** (n - 1), sq == int_matpow_00(M2, n))
        jac = (2 ** n + 2) // 3 if n % 2 == 0 else (2 ** n + 1) // 3
        assert all(ok) and vmax == jac and int(h[1]) == 3 * n * 2 ** n
        say(f"   {n:2d}   {str(ok[0]):5s}          {str(ok[1]):5s} ({supp:>10d})              {sq:>16d}  {vmax:6d}  {int(h[vmax]):4d}   {int(h[1])}")
    say("   max c_n = (2^n + 2)/3 (n even), (2^n + 1)/3 (n odd);  #{c_n = 1} = 3 n 2^n: True for all n above")
    same = True
    for n in range(1, nconv + 1):
        c, R = level_counts(n)
        hc = np.bincount(c.ravel())
        hc[0] = 0
        same &= np.array_equal(hc, H["pts"][n][:len(hc)]) and not H["pts"][n][len(hc):].any()
        if n == 9:      # 1D shadow: digits {-1,0,1} twice each -> hyperbinary representations, Stern's sequence
            proj = c.sum(1, dtype=np.int64)
            st = np.array([2 ** n * stern(m + 1) for m in range(2 ** n)])
            assert np.array_equal(proj[:2 ** n], st)
    say(f"   convolution on the full hexagon and rhombus refinement give the same histograms, n = 1..{nconv}: {same}")
    say("   1D shadow: sum_b c_9(a, b) = 2^9 * Stern(a + 2^9), a = -(2^9 - 1)..0: True")
    assert same
    c, R = level_counts(10)
    am = np.argwhere(c == c.max()) - R
    xy = np.stack([am[:, 0] + am[:, 1] / 2, am[:, 1] * math.sqrt(3) / 2], 1) / 2 ** 10
    say(f"   argmax of c_10: {len(am)} points at radius {np.hypot(*xy.T).min():.4f}..{np.hypot(*xy.T).max():.4f}"
        f" (1/sqrt3 = {1 / math.sqrt(3):.4f}), angles mod 60: "
        + ", ".join(f"{x:.2f}" for x in sorted(set(np.round(np.degrees(np.arctan2(xy[:, 1], xy[:, 0])) % 60, 2)))))


def check_matrix_products(H, n=7):
    """The triangle masses are matrix products: sums over a level-n triangle = 1^T M_w e_1."""
    MA = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    MB = [np.array(m) for m in ([[0, 0, 0], [1, 1, 0], [1, 0, 1]], [[1, 1, 0], [0, 0, 0], [0, 1, 1]],
                               [[1, 0, 1], [0, 1, 1], [0, 0, 0]])]
    ok = True
    for start, key in (([1, 0, 0], "delta"), ([0, 1, 1], "edge"), ([1, 1, 1], "ones")):
        vec = np.array([start])
        for _ in range(n):
            vec = np.concatenate([vec @ M.T for M in [MA] + MB])
        h = np.bincount(vec.sum(1), minlength=len(H[key][n]))
        ok &= np.array_equal(h, H[key][n])
    say(f"   triangle sums = 1^T M_w c_0 over all 4^{n} words in the four matrices A, B1, B2, B3: {ok}")
    assert ok


def render_density(path, n=12, width=3000, height=2600, ss=6, margin=1.03):
    """Exact, noise-free picture of mu: every level-n lattice triangle T carries its exact mass
    mu(T) = (c_n(x1) + c_n(x2) + c_n(x3)) / 6^(n+1); pixels average that density (ss x ss samples).

    Brightness = log of the density relative to the uniform one on the hexagon; one hue, dark = dense."""
    from PIL import Image
    c, R = level_counts(n)
    pad = 3
    cp = np.zeros((2 * R + 1 + 2 * pad,) * 2, np.int32)
    cp[pad:-pad, pad:-pad] = c
    off, N, scale = R + pad, 2.0 ** n, width / (2 * margin)
    sub = (np.arange(ss) + 0.5) / ss
    xs = ((np.arange(width)[:, None] + sub[None, :]).ravel() - width / 2) / scale
    out = np.zeros((height, width))
    for r0 in range(0, height, 64):
        r1 = min(height, r0 + 64)
        ys = (height / 2 - (np.arange(r0, r1)[:, None] + sub[None, :]).ravel()) / scale
        B = ys[:, None] * (2 / math.sqrt(3)) * N + 0 * xs[None, :]
        A = xs[None, :] * N - B / 2
        i, j = np.floor(A).astype(np.int64), np.floor(B).astype(np.int64)
        up = (A - i) + (B - j) < 1
        ok = (np.abs(i) < R + 2) & (np.abs(j) < R + 2)
        i, j = np.where(ok, i, 0) + off, np.where(ok, j, 0) + off
        s = cp[i + 1, j] + cp[i, j + 1] + np.where(up, cp[i, j], cp[i + 1, j + 1])
        out[r0:r1] = np.where(ok, s, 0).reshape(r1 - r0, ss, width, ss).mean((1, 3))
    dens = out * (2 / 3) ** n                      # 1 = uniform density on the hexagon
    total = dens.sum() / scale ** 2 / (3 * math.sqrt(3) / 2)
    inside = dens > 0
    lo, hi = math.log(0.02), math.log(12.0)
    t = np.clip((np.log(np.where(inside, dens, 1.0)) - lo) / (hi - lo), 0, 1)
    stops = np.array([(250, 249, 245), (214, 224, 236), (150, 178, 210), (78, 118, 170),
                      (32, 66, 120), (10, 26, 60), (2, 6, 20)], float)
    x = np.linspace(0, 1, 255)
    ramp = np.stack([np.interp(x, np.linspace(0, 1, len(stops)), stops[:, k]) for k in range(3)], 1)
    pal = np.vstack([[255, 255, 255], ramp]).round().astype(np.uint8)
    idx = np.where(inside, 1 + np.round(t * 254), 0).astype(np.uint8)
    im = Image.fromarray(idx, "P")
    im.putpalette(pal.tobytes())
    im.save(path, optimize=True)
    say(f"   {os.path.relpath(path, os.path.dirname(HERE))}: level {n}, {width}x{height} px, {ss}x{ss} samples/pixel;"
        f" total mass in the picture {total:.5f} (should be 1);"
        f" relative density {dens[inside].min():.4f}..{dens.max():.2f}, colour scale 0.02..12 (log)")
    return dens


# ====================================================================== C. spectrum

def returnable_differences(digits):
    """Differences s = S_n - S'_n of two copies that can still return to 0 (any integer digit set).

    A state outside the coordinate box of the digit differences can never come back, because
    |l(2s + d)| >= 2|l(s)| - max|l(d)| for each coordinate functional l."""
    dim = len(digits[0])
    diffs = {}
    for a in digits:
        for b in digits:
            d = tuple(x - y for x, y in zip(a, b))
            diffs[d] = diffs.get(d, 0) + 1
    bound = [max(abs(d[i]) for d in diffs) for i in range(dim)]
    zero = (0,) * dim
    edges, todo = {}, [zero]
    while todo:
        s = todo.pop()
        if s in edges:
            continue
        edges[s] = []
        for d in diffs:
            t = tuple(2 * x + y for x, y in zip(s, d))
            if all(abs(t[i]) <= bound[i] for i in range(dim)):
                edges[s].append(t)
                todo.append(t)
    back, grown = {zero}, True
    while grown:
        grown = False
        for s in edges:
            if s not in back and any(t in back for t in edges[s]):
                back.add(s)
                grown = True
    return back


def moment_matrix(digits, q):
    """Exact transfer matrix for q independent copies, by brute force over all len(digits)^q digit tuples.

    A state is the configuration (S^(1), ..., S^(q)) up to translation and relabelling of the copies,
    kept only while every pairwise difference can still return to 0.  Then
    sum_x c_n(x)^q = (T^n)[0][0]  with state 0 = "all copies coincide"."""
    back = returnable_differences(digits)

    def canon(points):
        pts = sorted(points)
        return tuple(tuple(x - y for x, y in zip(p, pts[0])) for p in pts)

    zero = canon([(0,) * len(digits[0])] * q)
    index, order, rows, i = {zero: 0}, [zero], [], 0
    while i < len(order):
        row = {}
        for vs in itertools.product(digits, repeat=q):
            new = [tuple(2 * x + y for x, y in zip(p, v)) for p, v in zip(order[i], vs)]
            if all(tuple(x - y for x, y in zip(new[a], new[b])) in back
                   for a in range(q) for b in range(a + 1, q)):
                t = canon(new)
                row[t] = row.get(t, 0) + 1
                if t not in index:
                    index[t] = len(order)
                    order.append(t)
        rows.append(row)
        i += 1
    return [[rows[i].get(t, 0) for t in order] for i in range(len(order))]


def multinomials(a, k):
    """All (m_1..m_k) >= 0 with sum a, with their multinomial coefficients."""
    if k == 1:
        yield (a,), 1
        return
    for m in range(a + 1):
        for rest, c in multinomials(a - m, k - 1):
            yield (m,) + rest, comb(a, m) * c


def partition_matrix(q):
    """The same q-copy matrix for the hexagon, lumped by the symmetries of the lattice.

    Copies that can still meet occupy a clique of L (a point, an edge or a unit triangle), so a state
    is the occupancy (a >= b >= c >= 0), a + b + c = q.  Returns (T, states) with integer entries."""
    parts = [(a, b, q - a - b) for a in range(q, -1, -1) for b in range(min(a, q - a), -1, -1)
             if 0 <= q - a - b <= b]
    idx = {p: i for i, p in enumerate(parts)}
    units = set(HEX)

    def near(p, r):
        return p == r or (p[0] - r[0], p[1] - r[1]) in units

    T = [[0] * len(parts) for _ in parts]
    for p in parts:
        groups = [(pos, m) for pos, m in zip([(0, 0), (1, 0), (0, 1)], p) if m]
        images = [{(2 * c[0] + v[0], 2 * c[1] + v[1]) for v in HEX} for c, _ in groups]
        cand = sorted(set().union(*images))
        cliques = [(t,) for t in cand]
        cliques += [k for k in itertools.combinations(cand, 2) if near(*k)]
        cliques += [k for k in itertools.combinations(cand, 3)
                    if near(k[0], k[1]) and near(k[0], k[2]) and near(k[1], k[2])]
        for K in cliques:
            poly = {(0,) * len(K): 1}              # occupancy generating function of the target clique
            for (_, m), im in zip(groups, images):
                allowed = [i for i, t in enumerate(K) if t in im]
                new = {}
                for e, coef in poly.items():
                    for split, mc in (multinomials(m, len(allowed)) if allowed else ()):
                        ee = list(e)
                        for i, mi in zip(allowed, split):
                            ee[i] += mi
                        new[tuple(ee)] = new.get(tuple(ee), 0) + coef * mc
                poly = new
            for e, coef in poly.items():
                if min(e) >= 1:                    # the image occupies exactly K
                    tp = tuple(sorted(e, reverse=True)) + (0,) * (3 - len(e))
                    T[idx[p]][idx[tp]] += coef
    return T, parts


def irreducible(T):
    """True if the non-negative matrix T is irreducible (its graph is strongly connected)."""
    A = (np.array(T, float) > 0).astype(float) + np.eye(len(T))
    return bool((np.linalg.matrix_power(A, len(T)) > 0).all())


def perron(T, digits=30):
    """Perron root of an integer matrix to `digits` digits and the irreducible factor it is a root of."""
    import sympy as sp
    x = sp.symbols("x")
    best = None
    for f, _ in sp.factor_list(sp.Matrix(T).charpoly(x).as_expr())[1]:
        if sp.degree(f, x) == 0:
            continue
        for r in sp.Poly(f, x).nroots(n=digits, maxsteps=200):
            if abs(sp.im(r)) < sp.Float(10) ** (-digits + 5) and (best is None or sp.re(r) > best[0]):
                best = (sp.re(r), f)
    return best


def exact_dq(H, qmax=12, qbrute=5):
    """Exact D_q for integer q >= 2 from the q-copy matrices; returns {q: (rho, tau, D_q, factor)}."""
    import sympy as sp
    import mpmath as mp
    mp.mp.dps = 30
    say("-- exact D_q for integer q  [proved reduction + exact matrices]")
    res = {}
    for q in range(2, qmax + 1):
        T, parts = partition_matrix(q)
        assert irreducible(T)
        if q <= qbrute:      # independent derivation: no symmetry reduction, no clique argument
            Tb = moment_matrix(HEX, q)
            same = all(int_matpow_00(T, n) == int_matpow_00(Tb, n) for n in range(1, 13))
            rb = max(abs(np.linalg.eigvals(np.array(Tb, float))))
            assert same and irreducible(Tb) and abs(rb - float(perron(T, 15)[0])) < 1e-8 * rb
            note = f"brute-force matrix {len(Tb)}x{len(Tb)} agrees"
        else:
            note = ""
        if q <= 8:           # sum_x c_n(x)^q = (T^n)_00 as exact integers, for all computed levels
            assert all(hist_moment(H["pts"][n], q) == int_matpow_00(T, n) for n in H["pts"])
            note += ("; " if note else "") + f"sum c_n^q = (T^n)_00 exactly, n = 1..{max(H['pts'])}"
        rho, f = perron(T)
        rho = mp.mpf(str(rho))
        tau = q * mp.log(6, 2) - mp.log(rho, 2)
        res[q] = (rho, tau, tau / (q - 1), f, len(parts))
        say(f"   q={q:2d}: {len(parts):2d} states, rho_q = {mp.nstr(rho, 18):22s} tau = {mp.nstr(tau, 14):18s}"
            f" D_q = {mp.nstr(tau / (q - 1), 14)}   {note}")
    for q in range(2, 7):
        say(f"   q={q}: rho_q is the largest root of  {sp.expand(res[q][3])}")
    c2 = mp.log(9 - 3 * mp.sqrt(3), 2)
    c3 = mp.log(9 * (mp.sqrt(73) - 7), 2) / 2
    say(f"   closed forms: D_2 = log2(9 - 3 sqrt3) = {mp.nstr(c2, 20)}  (difference {mp.nstr(abs(c2 - res[2][2]), 3)})")
    say(f"                 D_3 = (1/2) log2(9 (sqrt73 - 7)) = {mp.nstr(c3, 20)}  (difference {mp.nstr(abs(c3 - res[3][2]), 3)})")
    assert abs(c2 - res[2][2]) < mp.mpf(10) ** -25 and abs(c3 - res[3][2]) < mp.mpf(10) ** -25
    say("   q=4, q=5: quartics with Galois group S4 (no expression in nested square roots)")
    return res


def log_moment(h, q):
    """(log sum_v h[v] v^q,  weighted mean of log2 v with weights h[v] v^q), vectorised over q."""
    v = np.nonzero(h)[0]
    a = np.log(h[v].astype(float))[None, :] + np.atleast_1d(q)[:, None] * np.log(v.astype(float))[None, :]
    m = a.max(1, keepdims=True)
    w = np.exp(a - m)
    return m[:, 0] + np.log(w.sum(1)), (w * np.log2(v.astype(float))[None, :]).sum(1) / w.sum(1)


def aitken(x0, x1, x2):
    """Aitken extrapolation of a geometrically converging sequence (elementwise); falls back to x2."""
    d1, d2 = x1 - x0, x2 - x1
    den = d2 - d1
    ok = (np.abs(den) > 1e-13) & (np.abs(d2) < np.abs(d1))
    return np.where(ok, x2 - d2 * d2 / np.where(ok, den, 1.0), x2)


def tau_alpha(hists, q, n, base=6):
    """Ratio estimates at level n for `base` digits: tau_n(q) = q log2 base - log2(Z_n / Z_(n-1)),
    alpha_n(q) = d tau_n / dq, where Z_n(q) = sum of (value)^q over the level-n histogram."""
    z1, m1 = log_moment(hists[n], q)
    z0, m0 = log_moment(hists[n - 1], q)
    return np.atleast_1d(q) * math.log2(base) - (z1 - z0) / LN2, math.log2(base) - (m1 - m0)


def spectrum(hists, q, base=6):
    """Aitken-extrapolated (tau, alpha) from the three finest levels, and the raw finest estimates."""
    n = max(hists)
    t, a = zip(*(tau_alpha(hists, q, k, base) for k in (n - 2, n - 1, n)))
    return aitken(*t), aitken(*a), t[2], a[2]


def real_q(H, exact):
    """tau(q) for real q from the exact histograms; convergence in n and agreement with integer q."""
    say("-- tau(q), D_q for real q from exact c_n: tau_n(q) = q log2 6 - log2(sum c_n^q / sum c_(n-1)^q)  [numeric]")
    n = max(H["pts"])
    qs = np.array([0.5, 1.5, 2, 3, 4, 5, 6, 8])
    say("      q   " + "".join(f"   n={k:<2d}      " for k in range(n - 6, n + 1)) + "   Aitken        exact")
    for q in qs:
        vals = [tau_alpha(H["pts"], q, k)[0][0] / (q - 1) for k in range(n - 6, n + 1)]
        ext = spectrum(H["pts"], q)[0][0] / (q - 1)
        ex = f"{float(exact[int(q)][2]):.9f}  (err {abs(ext - float(exact[int(q)][2])):.1e})" if q == int(q) else ""
        say(f"   {q:4.1f}  " + " ".join(f"{x:.9f}" for x in vals) + f"  {ext:.9f}  {ex}")
    err = max(abs(spectrum(H["pts"], float(q))[0][0] - float(exact[q][1])) for q in range(2, 9))
    say(f"   largest |tau_Aitken - tau_exact| over q = 2..8: {err:.1e}")
    # the same exponents from the triangle masses of the 'edge' start (cleaner convergence)
    for q in (0.5, 2.0, 5.0):
        a = spectrum(H["pts"], q)[0][0]
        b = spectrum(H["edge"], q)[0][0]
        say(f"   q={q}: tau from points {a:.8f}, from triangle masses {b:.8f}")
    return err


def information_dimension(H):
    """D1 with rigorous two-sided bounds.

    The masses of the level-n triangles inside T0 are p(w) = 1^T M_w e_1 / 6^n: the law of the first n
    symbols of a hidden Markov process with 3 hidden states (P_i = M_i^T / 6).  For its entropy rate h,
    H(Y_n | Y_1..Y_(n-1), Z_1) <= h <= H(Y_n | Y_1..Y_(n-1))  (stationary start = vector (1,1,1)/3),
    and D1 = h / log 2.  Both sides are differences of entropies of exact integer histograms."""
    say("-- information dimension D1  [proved inequalities, evaluated on exact histograms]")

    def entropy(h, total):
        """Entropy (nats) of the probability vector {v / total with multiplicity h[v]}."""
        assert hist_moment(h, 1) == total
        v = np.nonzero(h)[0]
        return math.log(total) - math.fsum(int(h[x]) * x * math.log(x) for x in v) / total

    n_all = sorted(H["delta"])
    G = {n: entropy(H["delta"][n], 6 ** n) for n in n_all}
    F = {n: entropy(H["ones"][n], 3 * 6 ** n) for n in n_all}
    Hp = {n: entropy(H["pts"][n], 6 ** n) for n in n_all}
    lo = {n: (G[n] - G[n - 1]) / LN2 for n in n_all[1:]}
    hi = {n: (F[n] - F[n - 1]) / LN2 for n in n_all[1:]}
    say("    n   lower bound       upper bound       gap        H(S_n)-H(S_(n-1)) in bits")
    for n in n_all[1:]:
        if n >= 6:
            say(f"   {n:2d}   {lo[n]:.11f}   {hi[n]:.11f}   {hi[n] - lo[n]:.2e}   {(Hp[n] - Hp[n - 1]) / LN2:.9f}")
        assert lo[n] < hi[n] and (n == n_all[1] or (lo[n] > lo[n - 1] and hi[n] < hi[n - 1]))
    n = n_all[-1]
    ext_lo = lo[n] + (lo[n] - lo[n - 1]) / 2       # both gaps shrink by a factor 3 per level
    ext_hi = hi[n] - (hi[n - 1] - hi[n]) / 2
    est = (ext_lo + ext_hi) / 2
    say(f"   rigorous: {lo[n]:.10f} < D1 < {hi[n]:.10f}  (gap ratio per level {(hi[n] - lo[n]) / (hi[n - 1] - lo[n - 1]):.4f})")
    say(f"   extrapolated (ratio 1/3): from below {ext_lo:.11f}, from above {ext_hi:.11f}  ->  D1 = {est:.10f} +- {abs(ext_hi - ext_lo) + 2e-11:.0e}  [numeric]")
    return lo[n], hi[n], est


def extremes(H):
    """alpha_min, alpha_max and the two ends of the spectrum."""
    say("-- extreme local dimensions")
    n = max(H["pts"])
    vmax = [int(np.nonzero(H["pts"][k])[0].max()) for k in range(1, n + 1)]
    say(f"   [proved] (2^n - 1)/3 <= max c_n <= 2^(n-1)  ->  theta = 2,  alpha_min = log2(6/2) = log2 3 = {math.log2(3):.6f}")
    say(f"   [exact]  max c_n for n = 1..{n}: " + ", ".join(map(str, vmax)))
    say(f"   [proved] alpha_max = log2 6 = {LOG2_6:.6f}: at the 6 vertices and at the centre mu(B(x, r/2)) = mu(B(x, r))/6")
    say("   [proved] the whole boundary of the hexagon has local dimension log2 6, so dim{alpha = log2 6} >= 1")
    say("   [exact]  #{c_n = 1} = 3 n 2^n: lattice points of minimal multiplicity grow like 2^n, i.e. f = 1 there")


def negative_q(H):
    """Exploratory: partition function of triangle masses for q < 0 on the essential class."""
    say("-- q < 0 (exploratory)  [numeric, slow convergence]")
    n = max(H["edge"])
    for q in (-0.5, -1.0, -1.5, -2.0, -2.5, -3.0):
        r = [math.exp(log_moment(H["edge"][k], q)[0][0] - log_moment(H["edge"][k - 1], q)[0][0]) for k in range(n - 3, n + 1)]
        ext = float(aitken(np.array([r[1]]), np.array([r[2]]), np.array([r[3]]))[0])
        say(f"   q={q:5.1f}: growth of sum mu(T)^q on the essential class, n={n - 3}..{n}: "
            + " ".join(f"{x:.5f}" for x in r) + f"  Aitken {ext:.4f}   (boundary class: exactly 2)")
    say("   the triangles along the boundary (vector (1,0,0)) give growth exactly 2 for every q, so")
    say("   sum mu(T)^q grows like max(2, rho_e(q)); rho_e crosses 2 near q = -2.4 (rough): a phase transition")


def plot_spectrum(H, exact, d1, path):
    """Figure: D_q (left) and f(alpha) (right)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    ink, ink2, grid, blue, orange = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": "#bdbdbd",
                         "axes.labelcolor": ink, "xtick.color": ink2, "ytick.color": ink2,
                         "axes.linewidth": 0.8})
    comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.4, 5.3), dpi=170)

    # ---- left: D_q
    qp = np.concatenate([np.linspace(0, 0.98, 50), np.linspace(1.02, 12, 220)])
    tau = spectrum(H["pts"], qp)[0]
    qn = np.linspace(-2, -0.02, 60)
    taun = spectrum(H["edge"], qn)[0]
    dots = dict(ls="none", marker="o", ms=7.5, mfc=orange, mec="white", mew=1.6, zorder=5)
    lead = dict(arrowstyle="-", color=ink2, lw=0.8, shrinkA=3, shrinkB=5)
    ax.plot(qn, taun / (qn - 1), color=blue, lw=2, ls=(0, (1, 1.6)), solid_capstyle="round")
    ax.plot(qp, tau / (qp - 1), color=blue, lw=2, solid_capstyle="round")
    qi = np.array(sorted(exact))
    ax.plot(qi, [float(exact[q][2]) for q in qi], **dots)
    ax.plot([0, 1], [2, d1], **dots)
    ax.axhline(math.log2(3), color=ink2, lw=1.5, ls=(0, (6, 4)))
    ax.text(12.3, math.log2(3) + 0.008, "предел при q → ∞:  log₂3 ≈ 1,585", ha="right", va="bottom", color=ink2, fontsize=9.5)
    ax.annotate("D₀ = 2", (0, 2), xytext=(9, 6), textcoords="offset points", color=ink, fontsize=9.5)
    ax.annotate(f"D₁ ≈ {d1:.4f}".replace(".", ","), (1, d1), xytext=(9, 5), textcoords="offset points", color=ink, fontsize=9.5)
    ax.annotate("D₂ = log₂(9 − 3√3) ≈ 1,9275", (2, float(exact[2][2])), xytext=(10, 5), textcoords="offset points", color=ink, fontsize=9.5)
    ax.annotate("D₃ = ½ log₂(9(√73 − 7)) ≈ 1,8983", (3, float(exact[3][2])), xytext=(10, 5), textcoords="offset points", color=ink, fontsize=9.5)
    ax.annotate("точные значения при целых q ≥ 2\n(корни целочисленных многочленов)", (5, float(exact[5][2])),
                xytext=(-0.9, 1.685), textcoords="data", color=ink, fontsize=9.5, va="top", arrowprops=dict(lead, relpos=(0.62, 1)))
    ax.annotate("оценка по точным cₙ,\nn ≤ 14", (10.5, float(np.interp(10.5, qp, tau / (qp - 1)))),
                xytext=(8.3, 1.69), textcoords="data", color=ink, fontsize=9.5, va="top", arrowprops=dict(lead, relpos=(0.6, 1)))
    ax.annotate("q < 0: только численно", (-1.2, float(np.interp(-1.2, qn, taun / (qn - 1)))), xytext=(4, 16),
                textcoords="offset points", color=ink2, fontsize=9.5)
    ax.set_xlim(-2.3, 12.5)
    ax.set_ylim(1.55, 2.14)
    ax.set_xlabel("порядок q")
    ax.set_ylabel("обобщённая размерность D_q")
    ax.set_title("Размерности Реньи D_q шестиугольника main.rs", loc="left", color=ink, fontsize=11.5, pad=10)

    # ---- right: f(alpha)
    ql = np.concatenate([np.linspace(0, 12, 240), np.linspace(12, 60, 97)[1:]])
    t, a, _, _ = spectrum(H["pts"], ql)
    f = ql * a - t
    tn, an, _, _ = spectrum(H["edge"], qn)
    fn = qn * an - tn
    bx.plot([1.5, 2.0], [1.5, 2.0], color=ink2, lw=1.5, ls=(0, (6, 4)))
    bx.text(1.612, 1.665, "f = α", color=ink2, fontsize=9.5, rotation=39, ha="center", va="center")
    bx.plot(an, fn, color=blue, lw=2, ls=(0, (1, 1.6)), solid_capstyle="round")
    bx.plot(a, f, color=blue, lw=2, solid_capstyle="round")
    a0, a1 = float(a[0]), d1
    pts = [(math.log2(3), 0.0), (a1, a1), (a0, 2.0), (LOG2_6, 1.0)]
    bx.plot(*zip(*pts), **dots)
    bx.annotate("α_min = log₂3 ≈ 1,585:\nцентры шести треугольников\nи их уменьшенные копии", pts[0], xytext=(14, 12),
                textcoords="offset points", color=ink, fontsize=9.5, va="bottom")
    bx.annotate(f"q = 1:  α = f = D₁ ≈ {d1:.4f}".replace(".", ","), pts[1], xytext=(1.99, 1.60), textcoords="data",
                color=ink, fontsize=9.5, arrowprops=dict(lead, relpos=(0.08, 1)))
    bx.annotate(f"q = 0:  α ≈ {a0:.3f},  f = D₀ = 2".replace(".", ","), pts[2], xytext=(6, 9), textcoords="offset points",
                color=ink, fontsize=9.5)
    bx.annotate("α_max = log₂6 ≈ 2,585:\nвершины, центр и граница\nшестиугольника;  f = 1", pts[3], xytext=(-10, -8),
                textcoords="offset points", color=ink, fontsize=9.5, ha="right", va="top")
    bx.text(2.21, 1.885, "q < 0: только численно\n(до q = −2)", color=ink2, fontsize=9.5, va="bottom")
    bx.set_xlim(1.5, 2.66)
    bx.set_ylim(-0.08, 2.2)
    bx.set_xlabel("локальная размерность α")
    bx.set_ylabel("f(α) = min по q от (qα − τ(q))")
    bx.set_title("Спектр f(α): преобразование Лежандра от τ(q)", loc="left", color=ink, fontsize=11.5, pad=10)
    for axis in (ax, bx):
        axis.grid(True, color=grid, lw=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.xaxis.set_major_formatter(comma)
        axis.yaxis.set_major_formatter(comma)
    fig.tight_layout(w_pad=3)
    fig.savefig(path)
    plt.close(fig)
    say(f"   {os.path.relpath(path, os.path.dirname(HERE))} written;  alpha(0) = {a0:.5f} [numeric],"
        f"  f at q = 60: alpha = {a[-1]:.4f}, f = {f[-1]:.4f}")
    say(f"   consistency: alpha(q=1) = {float(spectrum(H['pts'], 1.0)[1][0]):.8f} (should be D1 = {d1:.8f})")
    return a0


def check_method():
    """The same machinery on measures with known answers."""
    say("-- method checks on known cases")
    cases = [("segment, digits {0,1}", [(0,), (1,)], 1.0),
             ("square, digits {0,1}^2", [(0, 0), (1, 0), (0, 1), (1, 1)], 2.0),
             ("Sierpinski triangle", [(0, 0), (1, 0), (0, 1)], math.log2(3))]
    for name, digits, expect in cases:
        dq = []
        for q in (2, 3, 4):
            T = moment_matrix(digits, q)
            rho = max(abs(np.linalg.eigvals(np.array(T, float))))
            dq.append((q * math.log2(len(digits)) - math.log2(rho)) / (q - 1))
        hs = {}
        for n in (6, 7, 8, 9):
            c = np.array(list(counts_generic(digits, n).values()))
            hs[n] = np.bincount(c)
        est = [spectrum(hs, q, len(digits))[0][0] / (q - 1) for q in (0.5, 2.5)]
        ent = [math.log(len(digits) ** n) - sum(m * v * math.log(v) for v, m in enumerate(hs[n]) if m) / len(digits) ** n
               for n in (8, 9)]
        d1 = (ent[1] - ent[0]) / LN2
        say(f"   {name:24s} D_2,3,4 (matrix) = " + ", ".join(f"{x:.9f}" for x in dq)
            + f";  D_0.5, D_2.5 (ratio) = {est[0]:.6f}, {est[1]:.6f};  D_1 (entropy) = {d1:.6f};  expected {expect:.9f}")
        assert max(abs(x - expect) for x in dq + est + [d1]) < 1e-9
    # overlapping 1D example: digits {0,1,2} in base 2 (= the shadow of the hexagon on a lattice direction)
    digits = [(0,), (1,), (2,)]
    ok = True
    for q in (2, 3, 4):
        T = moment_matrix(digits, q)
        for n in range(1, 12):
            sums = level_points(digits, n)[:, 0]           # brute force: all 3^n addresses
            ok &= int_matpow_00(T, n) == sum(int(m) ** q for m in np.bincount(sums))
    T2 = np.array(moment_matrix(digits, 2), float)
    rho = max(abs(np.linalg.eigvals(T2)))
    say(f"   overlapping digits {{0,1,2}}: (T^n)_00 = sum c_n^q by enumeration of all 3^n addresses, q=2,3,4, n=1..11: {ok}")
    say(f"       rho_2 = {rho:.12f} = (5 + sqrt17)/2 = {(5 + math.sqrt(17)) / 2:.12f} (sums of squares of Stern's rows:"
        f" a(n) = 5a(n-1) - 2a(n-2)),  D_2 = {math.log2(9 / rho):.9f}")
    assert ok and abs(rho - (5 + math.sqrt(17)) / 2) < 1e-10
    # biased coin as a digit multiset {0,0,1}: tau(q) = -log2((2/3)^q + (1/3)^q), D1 = H(1/3)/log 2
    digits = [(0,), (0,), (1,)]
    hs = {n: np.bincount(np.array(list(counts_generic(digits, n).values()))) for n in (8, 9, 10, 11)}
    qs = np.array([0.5, 2.0, 3.5, 6.0])
    t, a, _, _ = spectrum(hs, qs, 3)
    ent = [math.log(3 ** n) - sum(int(m) * v * math.log(v) for v, m in enumerate(hs[n]) if m) / 3 ** n for n in (10, 11)]
    d1, d1_ex = (ent[1] - ent[0]) / LN2, (math.log(3) - 2 / 3 * math.log(2)) / LN2
    t_ex = -np.log2((2 / 3) ** qs + (1 / 3) ** qs)
    a_ex = -((2 / 3) ** qs * math.log2(2 / 3) + (1 / 3) ** qs * math.log2(1 / 3)) / ((2 / 3) ** qs + (1 / 3) ** qs)
    T = moment_matrix(digits, 3)
    rho = max(abs(np.linalg.eigvals(np.array(T, float))))
    say(f"   biased coin (digits {{0,0,1}}): max |tau - exact| = {abs(t - t_ex).max():.1e}, max |alpha - exact| = {abs(a - a_ex).max():.1e},"
        f"  matrix q=3: tau = {3 * math.log2(3) - math.log2(rho):.9f} (exact {-math.log2((8 + 1) / 27):.9f}),"
        f"  D_1 = {d1:.9f} (exact {d1_ex:.9f})")
    assert abs(t - t_ex).max() < 1e-9 and abs(a - a_ex).max() < 1e-9 and abs(d1 - d1_ex) < 1e-9


# ====================================================================== D. octagon

def _octagon_rows(args):
    """Worker for octagon_pair_density: the rows i in [ia, ib) of the octant j <= i of the grid h Z^2."""
    mmax, levels, h, cut, ia, ib = args
    Rmax = cut * 2 ** mmax / h
    I = int(math.ceil(Rmax)) + 1
    idx = np.arange(I, dtype=np.float64)
    K = mmax + 6 if levels is None else levels
    sig = 2.0 ** -np.arange(0, mmax + 1)
    g = np.exp(-0.5 * (sig[:, None] * h * idx[None, :]) ** 2)
    tabs = []
    for k in range(1, K + 1):
        a = h * idx / 2 ** k
        tabs.append((np.cos(a) / 4, np.cos(a / math.sqrt(2)) / 2, np.cos(a / math.sqrt(2))))
    i2 = (h * idx) ** 2 / 4.0 ** K
    acc = np.zeros(len(sig))
    i0 = ia
    while i0 < ib:
        J = min(i0 + 64, int(math.sqrt(max(Rmax ** 2 - i0 ** 2, 0))) + 2)     # columns inside the disc
        i1 = min(ib, i0 + max(1, min(64, 2 ** 17 // J)))                       # keep a block in cache
        J = min(i1, J)                                                         # octant j <= i
        P = np.ones((i1 - i0, J))
        tmp = np.empty_like(P)
        for c4, C2, C in tabs:
            np.multiply.outer(C2[i0:i1], C[:J], out=tmp)
            tmp += c4[i0:i1, None]
            tmp += c4[None, :J]
            P *= tmp
        if levels is None:
            np.add.outer(i2[i0:i1], i2[:J], out=tmp)
            P *= np.exp(-tmp / 12 - tmp ** 2 / 960 - tmp ** 3 / 36288)
        P *= P
        ii, jj = np.arange(i0, i1)[:, None], np.arange(J)[None, :]
        w = np.where(jj < ii, 8.0, np.where(jj == ii, 4.0, 0.0))               # D8 symmetry weights
        w[:, 0] = np.where(np.arange(i0, i1) > 0, 4.0, 1.0)
        P *= w
        acc += (g[:, i0:i1] * (P @ g[:, :J].T).T).sum(1)
        i0 = i1
    return acc


def octagon_pair_density(mmax, levels=None, h=1.0, cut=6.5, workers=2):
    """K(sigma) = area * E[G_sigma(X - X')] for the octagon measure, sigma = 2^-m, m = 0..mmax.

    G_sigma is the Gaussian density of width sigma, so K -> area * ||density||_2^2 as sigma -> 0 if
    mu has an L2 density, and K grows without bound otherwise; K is increasing in m.  Uses
        E[G_sigma(X - X')] = (2 pi)^-2 * integral |mu^(xi)|^2 exp(-sigma^2 |xi|^2 / 2) d xi
    with the trapezoid rule on the grid h Z^2.  The integrand is the transform of a measure supported
    in |x| <= 2 smoothed by G_sigma, so the rule is exact up to exp(-(2 pi / h - 2)^2 / 2 sigma^2):
    h = 1 is safe for every sigma <= 1, h = 2.5 for sigma <= 1/16.
    mu^ = prod_k phi(xi / 2^k), phi(eta) = (cos x + cos y + 2 cos(x/sqrt2) cos(y/sqrt2)) / 4; phi agrees
    with the Bessel function J0(r) up to r^6, so the tail k > K is exp(-r^2/12 - r^4/960 - r^6/36288)
    with r = |xi| / 2^K <= 0.1 (relative error < 1e-13).  `levels` = n truncates the product (the level-n
    discrete measure), for testing against a brute-force sum over pairs.  Large grids are split between
    `workers` processes (rows i below / above 0.63 of the radius: equal areas of the octant j <= i)."""
    I = int(math.ceil(cut * 2 ** mmax / h)) + 1
    if workers > 1 and I > 20000:
        import multiprocessing as mp
        cuts = [0] + [int(I * math.sqrt(math.pi / 4 * k / workers)) for k in range(1, workers)] + [I]
        with mp.get_context("fork").Pool(workers) as pool:
            parts = pool.map(_octagon_rows, [(mmax, levels, h, cut, cuts[k], cuts[k + 1]) for k in range(workers)])
        acc = sum(parts)
    else:
        acc = _octagon_rows((mmax, levels, h, cut, 0, I))
    return acc * h * h / (2 * math.pi) ** 2 * 2 * math.sqrt(2)


def hexagon_pair_density(mmax, h=1.0, cut=6.5):
    """The same Gaussian pair density K(sigma) for the hexagon measure (control with a known answer:
    K must grow like (4 lambda)^m, i.e. the local exponent 2 - log2(K_m / K_(m-1)) -> D2 = 1.92746)."""
    I = int(math.ceil(cut * 2 ** mmax / h)) + 1
    idx = h * np.arange(I, dtype=np.float64)
    K = mmax + 10
    sig = 2.0 ** -np.arange(0, mmax + 1)
    w = np.full(I, 2.0)
    w[0] = 1.0                                             # x -> -x and y -> -y symmetry
    g = np.exp(-0.5 * (sig[:, None] * idx[None, :]) ** 2) * w[None, :]
    P = np.ones((I, I))
    for k in range(1, K + 1):                              # phi = (cos x + 2 cos(x/2) cos(sqrt3 y/2)) / 3
        a = idx / 2 ** k
        P *= (np.cos(a)[:, None] + 2 * np.outer(np.cos(a / 2), np.cos(a * math.sqrt(3) / 2))) / 3
    r2 = (idx[:, None] ** 2 + idx[None, :] ** 2) / 4.0 ** K
    P *= np.exp(-r2 / 12 - r2 * r2 / 960)
    P *= P
    return np.einsum("mi,ij,mj->m", g, P, g) * h * h / (2 * math.pi) ** 2 * 3 * math.sqrt(3) / 2


def line_pair_density(digits, mmax, h=1.0, cut=6.5):
    """1D analogue: K(sigma) = E[G_sigma(X - X')] for X = sum 2^-k a_k, a_k uniform on the real `digits`."""
    d = np.asarray(digits, float)
    d = d - d.mean()
    xi = h * np.arange(int(cut * 2 ** mmax / h) + 1)
    P = np.ones(len(xi), complex)
    for k in range(1, mmax + 40):
        P *= np.exp(1j * np.outer(xi / 2.0 ** k, d)).mean(1)
    A = np.abs(P) ** 2
    A[1:] *= 2
    return np.array([(np.exp(-0.5 * (2.0 ** -m * xi) ** 2) * A).sum() for m in range(mmax + 1)]) * h / (2 * math.pi)


def octagon(mmax):
    """Part D: is there an L2 density?  Deterministic evidence, no proof."""
    from scipy.spatial import cKDTree
    say("-- octagon (shadow of the 4D fractal)")
    z = np.exp(1j * np.pi / 4 * np.arange(4))
    W = np.stack([z.real, z.imag], 1)                       # images of e_1..e_4 in the plane
    for n in (4, 5):
        P = level_points(cross(4), n)
        xy = P @ W / 2 ** n
        distinct = len(np.unique(row_keys(P)))
        dmin = cKDTree(xy).query(xy, k=2)[0][:, 1].min()
        say(f"   [exact] level {n}: {distinct} = 8^{n} distinct points of Z^4, hence of the plane"
            f" (Z[zeta_8] has rank 4); closest pair {dmin:.3e} >= norm bound 4^-n / 2 = {4.0 ** -n / 2:.3e}")
        assert distinct == 8 ** n and dmin >= 4.0 ** -n / 2
    # quadrature against a brute-force sum over all pairs of level-4 points
    xy = level_points(cross(4), 4) @ W / 2 ** 4
    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
    quad = octagon_pair_density(7, levels=4)
    err = 0.0
    for m in (2, 3, 4, 5):
        s = 2.0 ** -m
        brute = np.exp(-d2 / (2 * s * s)).mean() / (2 * math.pi * s * s) * 2 * math.sqrt(2)
        err = max(err, abs(brute / quad[m] - 1))
    say(f"   [exact vs numeric] quadrature = brute-force sum over the 8^4 x 8^4 pairs of level-4 points:"
        f" relative difference {err:.1e}")
    assert err < 1e-9
    Kh = hexagon_pair_density(8)
    say("   control, hexagon by the same quadrature: local exponent 2 - log2(K_m / K_(m-1)) for m = 5..8: "
        + " ".join(f"{2 - math.log2(Kh[m] / Kh[m - 1]):.5f}" for m in range(5, 9)) + "  (D2 = 1.92746)")
    assert abs(2 - math.log2(Kh[8] / Kh[7]) - math.log2(9 - 3 * math.sqrt(3))) < 5e-4
    t = time.time()
    Ka = octagon_pair_density(8)                         # fine grid h = 1 (needed for sigma >= 1/8)
    K = octagon_pair_density(mmax, h=2.5, cut=5.0)       # coarse grid, valid for sigma <= 1/16
    agree = abs(Ka[5:] - K[5:9]).max()
    assert agree < 1e-11
    K[:5] = Ka[:5]
    say(f"   K(sigma) = area * E[G_sigma(X - X')], sigma = 2^-m  [numeric]   ({time.time() - t:.0f} s)")
    say(f"   two quadrature grids (h = 1 and h = 2.5) agree to {agree:.0e} for m = 5..8")
    say("     m   K               increment    ratio of increments   2^m * increment")
    for m in range(1, mmax + 1):
        d = K[m] - K[m - 1]
        r = d / (K[m - 1] - K[m - 2]) if m > 1 else float("nan")
        say(f"    {m:2d}   {K[m]:.10f}   {d:.4e}   {r:.4f}                {2 ** m * d:.4f}")
    # the same statistic for a 1D analogue with a known expected rate: the shadow of the Sierpinski
    # triangle measure (dimension log2 3) on a line of slope sqrt2; expected ratio 2^-(log2(3) - 1) = 2/3
    K1 = line_pair_density([0.0, 1.0, math.sqrt(2)], 16)
    d = np.diff(K1)
    say("   1D analogue, digits {0, 1, sqrt2}: ratio of increments for m = 6..16: "
        + " ".join(f"{d[m - 1] / d[m - 2]:.3f}" for m in range(6, 17)) + "   (expected limit 0.667)")
    return K


# ====================================================================== cross-check with the journal

def compare_with_journal(d2, fhat):
    """Only now look at chaos.py: its D2 and its Fourier value against ours."""
    say("-- comparison with chaos.py (journal code)")
    sys.path.insert(0, HERE)
    import chaos
    D2, lam = chaos.correlation_dimension(HEX)
    ang = np.pi / 3 * np.arange(6)
    V = np.stack([np.cos(ang), np.sin(ang)], 1)
    b1 = np.array([1, -1 / np.sqrt(3)])
    theirs = abs(chaos.fourier(V, (2 * np.pi * 2 ** 6 * b1)[None])[0])
    say(f"   D2: chaos.correlation_dimension = {D2:.12f}, ours = {d2:.12f}")
    say(f"   |mu^(2 pi 2^6 b1)|: chaos.fourier = {theirs:.9f}, ours = {fhat:.9f}")
    assert abs(D2 - d2) < 1e-10 and abs(theirs - fhat) < 1e-8


def main():
    deep = "--deep" in sys.argv
    os.makedirs(FIG, exist_ok=True)

    section("A. Independent check of journal claims 1-4")
    check_shadow()
    say("-- claim 2: XOR graph  [proved; exact check on integers]")
    check_hadamard()
    for d, n in ((3, 8), (4, 6), (5, 4), (6, 3)):
        check_xor(d, n)
    check_xor_automaton()
    fhat = check_fourier()
    check_d2()

    section("B. Exact level-n distribution")
    H = rhombus_histograms(14)
    check_counts(H)
    check_matrix_products(H)
    render_density(os.path.join(FIG, "m_exact_density.png"))

    section("C. Multifractal spectrum")
    exact = exact_dq(H)
    real_q(H, exact)
    lo, hi, d1 = information_dimension(H)
    extremes(H)
    negative_q(H)
    a0 = plot_spectrum(H, exact, d1, os.path.join(FIG, "m_spectrum.png"))
    check_method()

    section("D. Octagon")
    K = octagon(17 if deep else 16)

    section("Cross-check with the journal")
    compare_with_journal(float(exact[2][2]), fhat["b1"])

    section("Summary")
    say(f"   D_0 = 2 [proved];  D_1 in ({lo:.9f}, {hi:.9f}) [rigorous], ~ {d1:.10f} [numeric]")
    for q in range(2, 9):
        say(f"   D_{q} = {float(exact[q][2]):.12f} [exact: algebraic number of degree {exact[q][3].as_poly().degree()}]")
    say(f"   alpha_min = log2 3 = {math.log2(3):.6f} [proved], alpha(q=0) = {a0:.4f} [numeric], alpha_max = log2 6 = {LOG2_6:.6f} [proved]")
    say(f"   octagon: K(2^-{len(K) - 1}) = {K[-1]:.8f}, last increments ratio {(K[-1] - K[-2]) / (K[-2] - K[-3]):.3f} [numeric; no proof of an L2 density]")
    say(f"   total time {time.time() - T0:.0f} s")


if __name__ == "__main__":
    main()
