"""N-dimensional chaos game ("Sierpinski principle") and rendering helpers.

The original main.rs runs  g <- (g + v) / 2  over the 6 vertices of a hexagon.
Here the same rule runs in any dimension, and the result is projected to 2D
with the hidden (projected-away) coordinates encoded as colour.
"""
import numpy as np
from PIL import Image

# ---------------------------------------------------------------- vertex sets

def cross_polytope(n):
    """+-e_i in R^n: n=2 square(diamond), n=3 octahedron, n=4 16-cell."""
    e = np.eye(n)
    return np.concatenate([e, -e])


def hypercube(n):
    """All (+-1, ..., +-1) in R^n: n=3 cube, n=4 tesseract."""
    g = np.array(np.meshgrid(*[[-1.0, 1.0]] * n, indexing="ij"))
    return g.reshape(n, -1).T


def regular_polygon(k, phase=0.0):
    a = phase + 2 * np.pi * np.arange(k) / k
    return np.stack([np.cos(a), np.sin(a)], 1)


# ---------------------------------------------------------------- projections

def orthonormal_rows(M):
    """Gram-Schmidt the rows of M."""
    Q, _ = np.linalg.qr(np.asarray(M, float).T)
    return Q.T


def diagonal_view_3d():
    """Plane orthogonal to (1,1,1) + depth axis (1,1,1)/sqrt3.

    Octahedron vertices +-e_i land exactly on a regular hexagon."""
    P = orthonormal_rows([[1, -0.5, -0.5], [0, 1, -1]])
    d = np.ones(3) / np.sqrt(3)
    return P, d[None]


def coxeter_b4():
    """Coxeter plane of B4 (tesseract / 16-cell) and its orthogonal complement.

    e_k -> angle k*45deg in the visible plane, so +-e_i form a regular octagon.
    The complement ("internal space" in quasicrystal language) sends
    e_k -> angle k*135deg.  Both planes are orthogonal, together they span R^4.
    """
    k = np.arange(4)
    vis = np.stack([np.cos(k * np.pi / 4), np.sin(k * np.pi / 4)]) / np.sqrt(2)
    hid = np.stack([np.cos(3 * k * np.pi / 4), np.sin(3 * k * np.pi / 4)]) / np.sqrt(2)
    return vis, hid


def look_at(view, up=(0, 0, 1)):
    """Camera for 3D: `view` points from the object towards the eye.

    Returns (P, d): screen rows (right, up) and depth row (towards eye)."""
    d = np.asarray(view, float)
    d /= np.linalg.norm(d)
    right = np.cross(up, d)
    right /= np.linalg.norm(right)
    upv = np.cross(d, right)
    return np.stack([right, upv]), d[None]


def rotation(n, i, j, angle):
    R = np.eye(n)
    c, s = np.cos(angle), np.sin(angle)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


# ---------------------------------------------------------------- chaos game

def chaos_chunks(V, r=0.5, n_points=10_000_000, chains=20_000, burn=40,
                 seed=0, weights=None):
    """Yield chunks (chains x dim) of attractor points of  g <- g + r (v - g).

    r = 1/2 is exactly the rule from main.rs.  Many independent chains run
    in parallel (vectorised), each discards `burn` first steps.
    """
    rng = np.random.default_rng(seed)
    V = np.asarray(V, float)
    g = np.zeros((chains, V.shape[1]))
    steps = n_points // chains + burn
    for t in range(steps):
        idx = rng.choice(len(V), chains, p=weights)
        g += r * (V[idx] - g)
        if t >= burn:
            yield g


def fourier(V, xi, step=0.5, K=60):
    """Fourier transform of the attractor measure (its "diffraction amplitude").

    The chaos-game limit is X = sum_k step (1-step)^(k-1) v_k with independent
    uniform v_k, so  mu^(xi) = prod_k phi(step (1-step)^(k-1) xi),
    phi(eta) = mean_j exp(i eta . v_j).  K factors are plenty: the k-th factor
    differs from 1 by O(|xi|^2 (1-step)^(2k)).
    """
    V = np.asarray(V, float)
    out = np.ones(np.shape(xi)[:-1], complex)
    for k in range(K):
        out *= np.exp(1j * (step * (1 - step) ** k * xi) @ V.T).mean(-1)
    return out


def level_set(V, n, r=0.5):
    """All points  sum_{k=1..n} r^(k-1) (1-r) v_k  (every address of length n)."""
    V = np.asarray(V, float)
    T = np.zeros((1, V.shape[1]))
    for _ in range(n):
        T = (T[:, None, :] * r + (1 - r) * V[None]).reshape(-1, V.shape[1])
    return T


def exact_chunks(V, n, r=0.5, rows=64):
    """Every address of length n (len(V)**n points), yielded in chunks.

    Deterministic replacement for chaos_chunks: no sampling noise."""
    hi_n = n // 2
    hi, lo = level_set(V, hi_n, r), level_set(V, n - hi_n, r)
    lo = lo * r ** hi_n
    for i in range(0, len(hi), rows):
        yield (hi[i:i + rows, None, :] + lo[None]).reshape(-1, hi.shape[1])


# ---------------------------------------------------------------- rendering

def _bins(xy, size, extent):
    u = ((xy[:, 0] + extent) / (2 * extent) * size).astype(np.int64)
    v = ((extent - xy[:, 1]) / (2 * extent) * size).astype(np.int64)
    ok = (u >= 0) & (u < size) & (v >= 0) & (v < size)
    return v[ok] * size + u[ok], ok


def accumulate(chunks, P, H=None, size=1200, extent=None, V=None):
    """Project N-D points with P (2 x n) and optional hidden rows H (k x n).

    Returns count image and per-pixel mean of hidden coordinates.
    """
    if extent is None:
        extent = 1.04 * np.abs(np.asarray(V) @ P.T).max()
    cnt = np.zeros(size * size)
    hid = np.zeros((0 if H is None else len(H), size * size))
    for g in chunks:
        idx, ok = _bins(g @ P.T, size, extent)
        cnt += np.bincount(idx, minlength=size * size)
        if H is not None:
            h = (g @ H.T)[ok]
            for c in range(len(H)):
                hid[c] += np.bincount(idx, weights=h[:, c], minlength=size * size)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt > 0, hid / np.maximum(cnt, 1), 0)
    return cnt.reshape(size, size), mean.reshape(-1, size, size)


def tone(cnt, gamma=0.9, clip=99.7):
    """Log-density in [0,1]."""
    L = np.log1p(cnt)
    hi = np.percentile(L[cnt > 0], clip) if (cnt > 0).any() else 1
    return np.clip(L / hi, 0, 1) ** gamma


def hsv_to_rgb(h, s, v):
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    choices = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
    rgb = np.zeros(h.shape + (3,))
    for k, (a, b, c) in enumerate(choices):
        m = i == k
        rgb[m] = np.stack([a[m], b[m], c[m]], -1)
    return rgb


def save_gray(cnt, path, gamma=0.9):
    img = 1 - tone(cnt, gamma)
    Image.fromarray((255 * img).astype(np.uint8)).save(path)


def save_depth(cnt, mean, path, lo=None, hi=None, gamma=0.9):
    """One hidden coordinate -> hue (blue=far, red=near), density -> brightness."""
    d = mean[0]
    lo = d[cnt > 0].min() if lo is None else lo
    hi = d[cnt > 0].max() if hi is None else hi
    h = 0.66 * (1 - np.clip((d - lo) / (hi - lo + 1e-12), 0, 1))
    rgb = hsv_to_rgb(h, np.full_like(h, 0.85), tone(cnt, gamma))
    Image.fromarray((255 * rgb).astype(np.uint8)).save(path)


def save_phase(cnt, mean, path, gamma=0.9):
    """Two hidden coordinates -> hue = angle, saturation = radius."""
    a, b = mean[0], mean[1]
    h = (np.arctan2(b, a) / (2 * np.pi)) % 1
    rad = np.hypot(a, b)
    s = np.clip(rad / (np.percentile(rad[cnt > 0], 98) + 1e-12), 0, 1)
    rgb = hsv_to_rgb(h, 0.25 + 0.75 * s, tone(cnt, gamma))
    Image.fromarray((255 * rgb).astype(np.uint8)).save(path)


def zbuffer(chunks, P, d, size=900, extent=None, V=None, colour=None):
    """Keep the nearest point per pixel (largest depth d.x) -> a solid-looking surface.

    `colour` (k x n rows, optional) is sampled at that nearest point."""
    if extent is None:
        extent = 1.04 * np.abs(np.asarray(V) @ P.T).max()
    z = np.full(size * size, -np.inf)
    col = None if colour is None else np.zeros((len(colour), size * size))
    for g in chunks:
        idx, ok = _bins(g @ P.T, size, extent)
        dz = (g @ np.ravel(d))[ok]
        order = np.lexsort((dz, idx))          # last of each idx = nearest
        idx_s, dz_s = idx[order], dz[order]
        last = np.r_[idx_s[1:] != idx_s[:-1], True]
        ui, uz = idx_s[last], dz_s[last]
        better = uz > z[ui]
        z[ui[better]] = uz[better]
        if colour is not None:
            c = (g[ok][order][last] @ colour.T)[better]
            col[:, ui[better]] = c.T
    z = z.reshape(size, size)
    return z, None if col is None else col.reshape(-1, size, size)


def save_shaded(z, path, hue=None, light=(-0.5, -0.6, 0.62), px=None):
    """Lambert shading of a z-buffer; optional hue image in [0,1]."""
    mask = np.isfinite(z)
    zz = np.where(mask, z, np.nan)
    fill = np.nanmin(zz) if mask.any() else 0
    zz = np.where(mask, zz, fill)
    s = z.shape[0] / (px or 2.0)
    gy, gx = np.gradient(zz * s)
    n = np.stack([-gx, gy, np.ones_like(zz)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    L = np.array(light) / np.linalg.norm(light)
    lam = np.clip(n @ L, 0, 1)
    depth = (zz - zz[mask].min()) / (np.ptp(zz[mask]) + 1e-12)
    v = np.clip(0.18 + 0.62 * lam + 0.25 * depth, 0, 1)
    if hue is None:
        rgb = np.stack([v, v, v], -1) * np.array([1.0, 0.93, 0.8])
    else:
        rgb = hsv_to_rgb(hue % 1, np.full_like(v, 0.7), v)
    rgb[~mask] = 1.0
    Image.fromarray((255 * np.clip(rgb, 0, 1)).astype(np.uint8)).save(path)


def montage(paths, out, cols=None, pad=8, label_h=0):
    ims = [Image.open(p).convert("RGB") for p in paths]
    cols = cols or len(ims)
    w, h = ims[0].size
    rows = (len(ims) + cols - 1) // cols
    M = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * h + (rows + 1) * pad), "white")
    for k, im in enumerate(ims):
        M.paste(im, (pad + (k % cols) * (w + pad), pad + (k // cols) * (h + pad)))
    M.save(out)
