"""Reproduce every figure and number in RESEARCH.md.

    pip install numpy pillow matplotlib
    python research/experiments.py            # all experiments
    python research/experiments.py e3 verify  # only some
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chaos import (accumulate, chaos_chunks, correlation_dimension, coxeter_b4, cross_polytope,
                   exact_chunks, fourier, hypercube, level_set, look_at, montage, pair_density,
                   regular_polygon, save_depth, save_gray, save_phase, save_shaded, zbuffer)

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG, exist_ok=True)
f = lambda name: os.path.join(FIG, name)
LIGHT = (-0.45, 0.55, 0.7)

# 4D frame in which the 16-cell fractal is a graph over the cube:
# x, y, z = Hadamard rows, w = (1,1,1,1)/2.  X = 1/2 - x etc. lie in [0,1].
HADAMARD = np.array([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]]) / 2
W_AXIS = np.ones(4) / 2


def hue_from(c, mask):
    """Map a colour channel to hue 0.66 (blue, low) .. 0 (red, high)."""
    lo, hi = c[mask].min(), c[mask].max()
    return 0.66 * (1 - (c - lo) / (hi - lo + 1e-12))


def verify():
    """Numbers quoted in the journal."""
    print("-- exact counts of distinct points after n steps (lattice, no rounding)")
    for V, name in [(cross_polytope(3), "octahedron (3D)"), (cross_polytope(4), "16-cell (4D)")]:
        T = np.zeros((1, V.shape[1]), np.int64)
        D = V.astype(np.int64)
        counts = []
        for n in range(1, 8):
            T = np.unique((2 * T[:, None, :] + D[None]).reshape(-1, V.shape[1]), axis=0)
            counts.append(len(T))
        print(f"   {name:16s}", counts, " = %d^n" % len(V))

    print("-- 16-cell fractal is the graph W = X xor Y xor Z")
    g = next(iter(chaos_chunks(cross_polytope(4), n_points=500_000, chains=500_000, burn=60, seed=7)))
    X = 0.5 - g @ HADAMARD.T
    W = 0.5 - g @ W_AXIS
    q = lambda t: np.floor(t * 2 ** 40).astype(np.int64)
    xor = (q(X[:, 0]) ^ q(X[:, 1]) ^ q(X[:, 2])) / 2 ** 40
    print("   max |W - X^Y^Z| over 500k points =", np.abs(W - xor).max())
    # same statement in 5D: alternate vertices of the 5-cube (even number of minus signs),
    # coordinates X_i = 1/2 - x_i; then X5 = X1 xor X2 xor X3 xor X4
    V5 = hypercube(5) / 2
    V5 = V5[(V5 < 0).sum(1) % 2 == 0]
    g5 = next(iter(chaos_chunks(V5, n_points=300_000, chains=300_000, burn=60, seed=3)))
    x5 = q(0.5 - g5)
    print("   5D demihypercube: max |X5 - X1^X2^X3^X4| =",
          np.abs(x5[:, 4] - (x5[:, 0] ^ x5[:, 1] ^ x5[:, 2] ^ x5[:, 3])).max() / 2 ** 40)
    H, _ = np.histogramdd(X, bins=8, range=[[0, 1]] * 3)
    print("   shadow on the cube, 512 cells: rel. std = %.3f (Poisson noise %.3f)"
          % (H.std() / H.mean(), 1 / np.sqrt(H.mean())))


def e1():
    """3D: the hexagon of main.rs is the shadow of the octahedron flake."""
    V = cross_polytope(3)
    P, d = look_at((1, 1, 1))
    c, m = accumulate(chaos_chunks(V, n_points=8_000_000), P, d, size=900, V=V)
    save_gray(c, f("e1_hexagon_shadow_gray.png"))
    save_depth(c, m, f("e1_hexagon_shadow_depth.png"))
    for name, view, ext in [("diag", (1, 1, 1), 0.86), ("oblique", (1.0, 0.45, 0.75), 1.0)]:
        P, d = look_at(view)
        z, col = zbuffer(exact_chunks(V, 10), P, d, size=900, extent=ext, colour=d)
        save_shaded(z, f(f"e1_octahedron_flake_{name}_solid.png"),
                    hue=hue_from(col[0], np.isfinite(z)), px=2 * ext, light=LIGHT)
    montage([f("e1_hexagon_shadow_gray.png"), f("e1_octahedron_flake_diag_solid.png"),
             f("e1_octahedron_flake_oblique_solid.png")], f("e1_summary.png"))


def e2():
    """4D -> 2D: Coxeter plane (octagon), the direct analogue of the hexagon."""
    V = cross_polytope(4)
    vis, hid = coxeter_b4()
    c, m = accumulate(chaos_chunks(V, n_points=30_000_000, chains=100_000), vis, hid, size=1000, V=V)
    save_gray(c, f("e2_octagon_shadow_gray.png"))
    save_phase(c, m, f("e2_octagon_shadow_phase.png"))


def slice_points(c, N, B=30):
    """Exact slice W = c of the 16-cell fractal: all (x, y, x^y^c) on an N x N grid."""
    x, y = np.meshgrid(np.arange(N), np.arange(N))
    xi = (x.ravel() * (2 ** B // N)).astype(np.int64)
    yi = (y.ravel() * (2 ** B // N)).astype(np.int64)
    zi = xi ^ yi ^ int(c * 2 ** B)
    return np.stack([xi, yi, zi], 1) / 2 ** B - 0.5


def render_slice(c, N, size, path):
    P, d = look_at((0.62, -0.45, 0.65))
    z, col = zbuffer([slice_points(c, N)], P, d, size=size, extent=0.9, colour=np.array([[0, 0, 1.0]]))
    save_shaded(z, path, hue=0.62 - 0.62 * (col[0] + 0.5) * 0.9, px=1.8, light=LIGHT)


def e3():
    """Slices W = const of the 4D fractal are Sierpinski tetrahedra."""
    paths = []
    for k, c in enumerate([0, 1 / 8, 1 / 4, 3 / 8, 1 / 2, 5 / 8, 3 / 4, 1 - 2 ** -20]):
        p = f(f"_slice{k}.png")
        render_slice(c, 1400, 600, p)
        paths.append(p)
    montage(paths, f("e3_slices_montage.png"), cols=4)
    for p in paths:
        os.remove(p)

    frames, F = [], 64
    tmp = f("_frame.png")
    for k in range(F + 1):
        render_slice(min(k / F, 1 - 2 ** -20), 900, 420, tmp)
        im = Image.open(tmp).convert("RGB")
        dr = ImageDraw.Draw(im)
        dr.rectangle([20, 392, 400, 402], outline=(120, 120, 120))
        dr.rectangle([20, 392, 20 + 380 * k / F, 402], fill=(60, 60, 60))
        dr.text((20, 372), f"W = {k / F:.3f}", fill=(40, 40, 40))
        frames.append(im.quantize(colors=255, method=Image.Quantize.MEDIANCUT))
    os.remove(tmp)
    seq = frames + frames[::-1][1:-1]
    seq[0].save(f("e3_slices_sweep.gif"), save_all=True, append_images=seq[1:], duration=90, loop=0, optimize=True)


def e4():
    """The 4D fractal as a cube coloured by its hidden coordinate W = X^Y^Z."""
    N, B = 1100, 30
    u, v = np.meshgrid((np.arange(N) + 0.5) / N, (np.arange(N) + 0.5) / N)
    u, v = u.ravel(), v.ravel()

    def face(axis, val, keep=None):
        cols = [None] * 3
        o = [a for a in range(3) if a != axis]
        cols[axis], cols[o[0]], cols[o[1]] = np.full_like(u, val), u, v
        p = np.stack(cols, 1)
        return p if keep is None else p[keep(p)]

    def solid(notch):
        for ax in range(3):
            for val in (0.0, 1 - 1e-9):
                if notch and val > 0.5:
                    yield face(ax, val, lambda p: ~np.all(p > 0.5, 1))
                else:
                    yield face(ax, val)
            if notch:
                yield face(ax, 0.5, lambda p, ax=ax: np.all(np.delete(p, ax, 1) > 0.5, 1))

    q = lambda t: np.floor(np.clip(t + 0.5, 0, 1 - 1e-12) * 2 ** B).astype(np.int64)
    paths = []
    for name, notch, view in [("diag", False, (1, 1, 1)), ("notch_diag", True, (1, 1, 1)),
                              ("notch", True, (1.0, 0.62, 0.78))]:
        P, d = look_at(view)
        z, col = zbuffer((p - 0.5 for p in solid(notch)), P, d, size=760, extent=0.92, colour=np.eye(3))
        W = (q(col[0]) ^ q(col[1]) ^ q(col[2])) / 2 ** B
        p = f(f"_cube_{name}.png")
        save_shaded(z, p, hue=0.66 * (1 - W), px=1.84, light=LIGHT)
        paths.append(p)
    montage(paths, f("e4_cube_W.png"))
    for p in paths:
        os.remove(p)


HEX = regular_polygon(6)                    # the vertices of main.rs (unit radius)
OCT = regular_polygon(8)                    # Coxeter-plane shadow of the 16-cell


def e5():
    """Diffraction: what X-rays would see if matter were distributed like the fractal."""
    # 1. The rigorous test.  Hexagon vertices generate the triangular lattice L;
    #    for G in the dual lattice, every step v.G is an integer, so
    #    mu^(2pi 2^n G) = mu^(2pi G) for all n: the amplitude never decays.
    b1, b2 = np.array([1, -1 / np.sqrt(3)]), np.array([0, 2 / np.sqrt(3)])
    assert np.allclose(HEX @ b1, np.round(HEX @ b1)) and np.allclose(HEX @ b2, np.round(HEX @ b2))
    print("-- hexagon: |mu^(2pi 2^n G)| for n = 0, 2, ..., 10")
    for name, G in [("G = b1", b1), ("G = b1+b2", b1 + b2), ("G = 2b1+b2", 2 * b1 + b2)]:
        vals = [abs(fourier(HEX, (2 * np.pi * 2 ** n * G)[None])[0]) for n in range(0, 12, 2)]
        print(f"   {name:11s}", " ".join(f"{v:.6f}" for v in vals))
    U = np.array([[0.0], [1.0]])
    print("   control, uniform measure on [0,1]: |mu^(2pi m)| =",
          [round(abs(fourier(U, np.array([[2 * np.pi * m]]))[0]), 12) for m in (1, 2, 3)])

    # 2. Diffraction pictures: log10 |mu^|^2, bright = strong.
    def picture(V, Q, N, path):
        t = np.linspace(-Q, Q, N)
        X, Y = np.meshgrid(t, -t)
        I = np.abs(fourier(V, np.stack([X, Y], -1))) ** 2
        L = np.clip((np.log10(I + 1e-12) + 6) / 6, 0, 1) ** 1.3
        rgb = np.stack([L * 255, L * 236, L * 205], -1)
        Image.fromarray(rgb.astype(np.uint8)).save(path)
        return path
    paths = [picture(V, Q, 700, f(f"_diff_{n}_{k}.png"))
             for n, V in [("hex", HEX), ("oct", OCT)] for k, Q in enumerate([2 * np.pi * 6, 2 * np.pi * 48])]
    montage(paths, f("e5_diffraction.png"), cols=2)
    for p in paths:
        os.remove(p)


# lattice coordinates of the same vertex sets, for the exact transfer-matrix computation
HEX_LATTICE = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]
CROSS = lambda n: [tuple(r) for r in np.concatenate([np.eye(n, dtype=int), -np.eye(n, dtype=int)])]


def e6():
    """Correlation dimension: exact for lattice figures, pair counting for the octagon."""
    print("-- exact D2 (transfer matrix)")
    for name, digits, expect in [
            ("segment {0,1} (control)", [(0,), (1,)], 1.0),
            ("Sierpinski triangle (control)", [(0, 0), (1, 0), (0, 1)], np.log2(3)),
            ("hexagon of main.rs", HEX_LATTICE, np.log2(9 - 3 * np.sqrt(3))),
            ("its 1D shadow {-1,0,1} (Stern)", [(-1,), (0,), (1,)], np.log2(18 / (5 + np.sqrt(17)))),
            ("octahedron flake, 3D", CROSS(3), np.log2(6)),
            ("16-cell fractal, 4D", CROSS(4), 3.0)]:
        D2, lam = correlation_dimension(digits)
        assert abs(D2 - expect) < 1e-9
        print(f"   {name:30s} D2 = {D2:.6f}   lambda = {lam:.6f}")
    print("   hexagon: lambda = (3 + sqrt 3)/18, D2 = log2(9 - 3 sqrt 3)")

    # Independent check by counting pairs of sampled points that share a cell.
    # clustering = P(same cell) / P(same cell for a uniform distribution on the polygon).
    ms = list(range(2, 12))
    area = {"hex": 3 * np.sqrt(3) / 2, "oct": 2 * np.sqrt(2)}
    curves = {}
    for key, V in [("hex", HEX), ("oct", OCT)]:
        S = pair_density(V, ms)
        local = [np.log2(S[m] / S[m + 1]) for m in ms[:-1]]
        curves[key] = np.array([S[m] * 4 ** m * area[key] / (2 * 1.0001) ** 2 for m in ms])
        print(f"-- {key}: local D2 by scale:", " ".join(f"{x:.3f}" for x in local))
        print(f"   {key}: clustering factor:  ", " ".join(f"{x:.3f}" for x in curves[key]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#8c8c8c", "axes.labelcolor": "#333333",
                         "xtick.color": "#5c5c5c", "ytick.color": "#5c5c5c"})
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=150)
    names = {"hex": "шестиугольник (main.rs):\nрастёт без предела, ×1,05 за шаг",
             "oct": "восьмиугольник (4D-тень):\nвыходит на постоянную"}
    colours = {"hex": "#257de0", "oct": "#f47230"}
    for key in ["hex", "oct"]:
        ax.plot(ms, curves[key], color=colours[key], lw=2, marker="o", ms=5,
                markeredgecolor="white", markeredgewidth=1)
        ax.annotate(names[key], (ms[-1], curves[key][-1]), xytext=(10, 0), textcoords="offset points",
                    va="center", color="#333333", fontsize=10, annotation_clip=False)
    ax.set_xticks(ms)
    ax.set_xticklabels([f"1/{2 ** m}" if m % 2 == 0 else "" for m in ms])
    ax.set_xlabel("размер ячейки (доля ширины фигуры)")
    ax.set_ylabel("скученность: пары рядом / пары рядом\nпри равномерном распределении")
    ax.grid(True, axis="y", color="#e6e6e6", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(ms[0] - 0.3, ms[-1] + 0.3)
    fig.tight_layout()
    fig.subplots_adjust(right=0.68)
    fig.savefig(f("e6_clustering.png"))
    plt.close(fig)


def e7():
    """Cellular automaton: 'XOR of the six neighbours' draws the octahedron flake."""
    # Over GF(2), (sum of the six shifts)^(2^n - 1) = prod_k (sum of shifts by 2^k), and the
    # 6^n products are distinct points, so nothing cancels: the pattern at time 2^n - 1,
    # started from one cell, is exactly the level-n point set of the chaos game.
    V = cross_polytope(3).astype(np.int64)
    for n in range(1, 5):
        N = 2 ** n
        a = np.zeros((2 * N + 1,) * 3, np.uint8)
        a[N, N, N] = 1
        for _ in range(2 ** n - 1):
            a = (np.roll(a, 1, 0) ^ np.roll(a, -1, 0) ^ np.roll(a, 1, 1) ^ np.roll(a, -1, 1)
                 ^ np.roll(a, 1, 2) ^ np.roll(a, -1, 2))
        S = np.zeros((1, 3), np.int64)
        for _ in range(n):
            S = (2 * S[:, None, :] + V[None]).reshape(-1, 3)
        same = {tuple(p - N) for p in np.argwhere(a)} == {tuple(p) for p in S}
        assert same
        print(f"   n = {n}: automaton at t = {2 ** n - 1} has {int(a.sum())} live cells = 6^{n}, equal to level set: {same}")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["verify", "e1", "e2", "e3", "e4", "e5", "e6", "e7"]
    for name in todo:
        print(f"== {name}: {globals()[name].__doc__.strip().splitlines()[0]}")
        globals()[name]()
