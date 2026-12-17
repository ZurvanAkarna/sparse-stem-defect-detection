"""Fixed WSe2 registration, physical evidence and two-shell classifier."""

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as nd
from scipy import sparse
from scipy.signal.windows import tukey
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree
from torch import nn

from inputs import ROOT, FitError

TOL = 4.0
N = 1024
y, x = np.mgrid[:N, :N]
radius_fft = np.hypot(x - 512, y - 512)
w = np.outer(np.hanning(N), np.hanning(N))


def geom(a, m, window=w):
    z = np.zeros_like(a)
    z[m] = a[m] - a[m].mean()
    p = np.abs(np.fft.fftshift(np.fft.fft2(z * window)))
    pp = p * ((radius_fft > 65) & (radius_fft < 82))
    v = []
    for j in range(3):
        b, c = np.unravel_index(pp.argmax(), pp.shape)
        l = np.log(p[b - 1 : b + 2, c - 1 : c + 2] + 1e-10)

        def peak(u):
            return 0.5 * (u[0] - u[2]) / (u[0] + u[2] - 2 * u[1])

        v.append([c - 512 + peak(l[1]), b - 512 + peak(l[:, 1])])
        for i, h in [(b, c), (1024 - b, 1024 - c)]:
            pp[i - 5 : i + 6, h - 5 : h + 6] = 0
    v = np.array(v)
    v[1] *= -np.sign(v[1] @ v[0])
    v[2] *= -np.sign(v[2] @ v[0])
    if np.linalg.norm(v.sum(0)) > 3:
        raise ValueError("reciprocal closure failed")
    G = (v - v.mean(0))[:2] / N
    Y, X = np.where(m)
    t = (G @ np.array([X, Y]) % 1 * 48).astype(int)
    idx = t[0] * 48 + t[1]

    def hist(weights):
        return nd.gaussian_filter(
            np.bincount(idx, weights=weights, minlength=2304).reshape(48, 48),
            2,
            mode="wrap",
        )

    s = hist(a[m]) / np.maximum(hist(None), 1e-8)
    motif = s.copy()
    i, j = np.indices(s.shape)
    f = []
    for _ in range(2):
        b, c = np.unravel_index(s.argmax(), s.shape)
        f.append([(b + 0.5) / 48, (c + 0.5) / 48])
        s[
            ((i - b + 24) % 48 - 24) ** 2 + ((j - c + 24) % 48 - 24) ** 2 < 14**2
        ] = -np.inf
    # Enforce the two-site motif at very low coverage or when free peaks collide.
    uv = np.array(f)
    sep = np.min(
        np.linalg.norm(
            (uv[1] - uv[0] + np.mgrid[-1:2, -1:2].reshape(2, -1).T)
            @ np.linalg.inv(G).T,
            axis=1,
        )
    )
    if m.mean() < 0.075 or sep <= 8.05:
        # A triangular direct basis with 60 degree angle has two possible Se offsets.
        candidates = []
        for step in (-16, 16):
            pair = motif + 0.75 * np.roll(motif, (-step, -step), axis=(0, 1))
            q = np.array(np.unravel_index(pair.argmax(), pair.shape))
            candidates.append((pair.max(), q, step))
        _, q, step = max(candidates, key=lambda item: item[0])
        f = [(q + 0.5) / 48, ((q + step) % 48 + 0.5) / 48]
    grid = np.mgrid[-160:161, -160:161].reshape(2, -1).T
    P = np.vstack([(grid + u) @ np.linalg.inv(G).T for u in f])
    keep = ((P >= 0) & (P < N)).all(1)
    if not 7800 < keep.sum() < 11500:
        raise FitError("Implausible site count")
    return (P[keep], np.repeat([0, 1], len(grid))[keep])


def combine(one, empty, sub):
    return np.where(
        sub,
        np.logaddexp(one + np.log(0.033), empty + np.log(0.001)) - np.log(0.966),
        empty + np.log(0.001 / 0.999),
    )


def joint(a, m, P, sub):
    Y, X = np.where(m)
    y = a[Y, X]
    n = len(P)
    dist, idx = cKDTree(P).query(np.column_stack([X, Y]), k=3)
    weights = np.exp(-0.5 * (dist / np.where(sub[idx], 2.6, 2.2)) ** 2)
    B = sparse.csr_matrix(
        (weights.ravel(), idx.ravel(), np.arange(0, 3 * len(y) + 1, 3)),
        shape=(len(y), n),
    )
    design = np.column_stack(
        [np.ones(len(y)), B @ (sub == 0).astype(float), B @ sub.astype(float)]
    )
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    beta[1:] = np.clip(beta[1:], [40, 25], [140, 95])
    baseline = design @ beta
    # Shrink 32 px tile offsets when sampled pixels are scarce.
    tile = (Y // 32) * 32 + X // 32
    offset = np.bincount(tile, np.clip(y - baseline, -30, 30)) / (
        np.bincount(tile) + 100.0
    )
    baseline = np.maximum(baseline + offset[tile], 6.0)
    iv = 1 / (3.4 * baseline + 7)
    gram = (B.T @ B.multiply(iv[:, None])).tocsr()
    rhs = B.T @ (iv * (y - baseline))
    diag = gram.diagonal()
    A = gram + sparse.diags(np.where(sub, 1 / 10**2, 1 / 11**2))
    pre = sparse.diags(1 / A.diagonal())
    delta, code = cg(A, rhs, M=pre, atol=0.0, maxiter=16, rtol=1e-5)
    if code != 0:
        import warnings

        warnings.warn(
            f"Column solver returned {code}. Inspect the fit before interpreting calls."
        )
    S = gram @ delta - rhs - diag * delta

    def odds(loss):
        return (loss * S - 0.5 * loss**2 * diag) / (1 + np.where(sub, 9.0, 16.0) * diag)

    loss = np.where(sub, beta[2], beta[1])
    score = combine(odds(0.48 * beta[2]), odds(loss), sub)
    # Frame-adaptive variance scale and occupancy-dependent expected contrast.
    residual = y - baseline
    scale = np.clip(np.mean(np.minimum(residual**2 / baseline, 25)), 1.0, 7.0)
    # First-order shifts estimated on the nearest site, pooled across neighbourhoods.
    owner = idx[:, 0]

    def by(v):
        return np.bincount(owner, v, minlength=n)

    ww = np.where(sub[owner], 2.6, 2.2) ** 2
    g0 = weights[:, 0] * loss[owner] / ww
    dx0 = (X - P[owner, 0]) * g0
    dy0 = (Y - P[owner, 1]) * g0
    distances, nn = cKDTree(P).query(P, k=57)
    smooth = np.exp(-0.5 * (distances / 26) ** 2)
    smooth[:, 0] = 0

    def pool_local(v):
        return np.einsum("ij,ij->i", smooth, v[nn])

    def drift(grad):
        num = by(grad * np.clip(residual, -28, 28))
        den = by(grad**2)
        global_shift = np.sum(num) / (np.sum(den) + 1000.0)
        return np.clip(
            (pool_local(num) + 14000 * global_shift) / (pool_local(den) + 14000),
            -1.6,
            1.6,
        )

    sx, sy = drift(dx0), drift(dy0)
    # A leave-site-out, shrinkage estimate of local dimming.
    local = pool_local(by(np.clip(residual, -30, 30))) / (
        pool_local(by(np.ones(len(y)))) + 70
    )
    # Relative shift and background correction are applied to the expected image only.
    G = np.exp(
        -0.5
        * (
            (X[:, None] - P[idx, 0] - sx[idx]) ** 2
            + (Y[:, None] - P[idx, 1] - sy[idx]) ** 2
        )
        / np.where(sub[idx], 2.6, 2.2) ** 2
    )
    altbase = np.maximum(
        baseline + np.sum((G - weights) * loss[idx], axis=1) + local[owner], 6.0
    )
    # Correct for the small deficit bias in the mean profile of the majority class.
    altbase += np.sum(G * np.where(sub[idx], 0.016, 0.002) * loss[idx], axis=1)
    neighbor = np.sum(G * delta[idx], axis=1)

    def evidence():
        g, mu, nbr = G, altbase, neighbor
        result = np.zeros((2, n))
        information = np.zeros(n)
        for j in range(3):
            site = idx[:, j]
            shape = g[:, j]
            intact = np.maximum(mu + nbr - shape * delta[site], 6.0)
            full = loss[site] * shape

            def add(v):
                return np.bincount(site, v, minlength=n)

            information += add(full**2 / (scale * intact))
            for z, frac in enumerate([np.where(sub[site], 0.46, 0.57), 1.0]):
                alt = np.maximum(intact - full * frac, 5.0)
                result[z] += add((y * np.log(alt / intact) + intact - alt) / scale)
        # Temper evidence for residual column variation. W may be dim or empty.
        result /= 1 + (0.05**2) * information
        prior1 = np.where(sub, 0.033, 0.002)
        prior0 = np.where(sub, 0.0015, 0.002)
        score2 = np.logaddexp(
            result[0] + np.log(prior1), result[1] + np.log(prior0)
        ) - np.log1p(-prior1 - prior0)
        return score2, information

    refined, information = evidence()
    if not np.isfinite(refined).all():
        raise FitError("Nonfinite refined evidence")
    return dict(
        joint=score,
        refined=refined,
        power=0.46**2 * information,
    )


def register(a, m, P, sub):
    # Fit a shared affine field to all observed pixels, with robust downweighting.
    Y, X = np.where(m)
    y = a[Y, X]
    Q = P.copy()
    uv = np.column_stack([np.ones(len(P)), (P - 512) / 512])
    near = cKDTree(P).query(np.column_stack([X, Y]), k=3)[1]
    sigma2 = np.where(sub[near], 2.6, 2.2) ** 2
    for _ in range(3):
        dx = X[:, None] - Q[near, 0]
        dy = Y[:, None] - Q[near, 1]
        g = np.exp(-0.5 * (dx**2 + dy**2) / sigma2)
        design = np.column_stack(
            [np.ones(len(y)), (g * (1 - sub[near])).sum(1), (g * sub[near]).sum(1)]
        )
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        e = y - design @ beta
        amp = np.clip(beta[1:], 25, 130)[sub[near]]
        basis = np.column_stack([np.ones(len(y)), (X - 512) / 512, (Y - 512) / 512])
        J = np.hstack(
            [basis * ((v * g * amp / sigma2).sum(1)[:, None]) for v in (dx, dy)]
        )
        weight = np.minimum(1, 28 / (abs(e) + 1e-8))
        H = J.T * weight
        step = np.linalg.solve(H @ J + np.eye(6) * 1500, H @ e).reshape(2, 3)
        Q += np.clip(uv @ step.T, -0.85, 0.85)
    if (
        np.max(np.linalg.norm(Q - P, axis=1)) > 3
        or cKDTree(Q).query(Q, k=2)[0][:, 1].min() <= 2 * TOL
    ):
        return P
    return Q


def grid_for(a, m, window=w):
    try:
        P, sub = geom(np.where(m, a, 0.0), m, window)
        if cKDTree(P).query(P, k=2)[0][:, 1].min() <= 2 * TOL:
            return None
        return P, sub
    except (ValueError, AssertionError, np.linalg.LinAlgError, IndexError):
        return None


taper9 = np.outer(tukey(N, 0.5), tukey(N, 0.5))


def locate(obs, m):
    for window in (w, taper9):
        grid = grid_for(obs, m, window)
        if grid is None:
            continue
        P, sub = grid
        P = register(obs, m, P, sub)
        Y, X = np.where(m)
        d, j = cKDTree(P).query(np.c_[X, Y])
        means = [
            obs[Y[sel], X[sel]].mean() if sel.any() else np.nan
            for sel in [(d < 2.2) & (sub[j] == i) for i in [0, 1]]
        ]
        if np.isfinite(means).all():
            return P, sub if means[0] >= means[1] else 1 - sub
    return None


def features(a, m, P, sub, v, joint, power):
    # All photometry uses only observed pixels.
    Y, X = np.where(m)
    y = a[Y, X].astype(float)
    d, owner = cKDTree(P).query(np.column_stack([X, Y]))
    n = len(P)

    def sums(values):
        return np.bincount(owner, weights=values, minlength=n)

    g = np.exp(-0.5 * (d / np.where(sub[owner], 2.6, 2.2)) ** 2)
    A = np.column_stack([np.ones(len(y)), g * (1 - sub[owner]), g * sub[owner]])
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    amp = np.maximum(15, b[1:])[sub[owner]]
    res = (A @ b - y) / amp
    strength = sums(g * g)
    loss = sums(g * res) / (strength + 0.05)
    spread = np.sqrt(sums((g * (res - g * loss[owner])) ** 2) / (strength + 0.05))
    inner = d < 1.6
    core = sums(g * res * inner) / (sums(g * g * inner) + 0.05)
    outer = sums(g * res * ~inner) / (sums(g * g * ~inner) + 0.05)
    count = sums(np.ones_like(y))
    near = cKDTree(P).query(P, k=20)[1][:, 1:]
    local = np.median(loss[near], axis=1)
    return np.column_stack(
        [
            np.clip(v, -30, 30),
            np.clip(joint, -30, 30),
            sub,
            np.log1p(power),
            loss,
            spread,
            core,
            outer,
            np.log1p(count),
            np.log1p(strength),
            local,
            loss - local,
        ]
    )


def extract(obs, m):
    grid = locate(obs, m)
    if grid is None:
        raise FitError("Could not register the WSe2 lattice.")
    P, sub = grid
    fit = joint(obs, m, P, sub)
    X = features(obs, m, P, sub, fit["refined"], fit["joint"], fit["power"])
    if not np.isfinite(X).all():
        raise FitError("Nonfinite node features")
    neighbors = cKDTree(P).query(P, k=10)[1][:, 1:]
    return dict(
        P=P,
        sub=sub,
        ix=neighbors,
        X=X.astype("float32"),
        edge=np.minimum(P, N - 1 - P).min(axis=1),
    )


class NodeNet(nn.Module):
    """Three nearest and six second-shell neighbors on the honeycomb grid."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU()
        )
        self.decode = nn.Sequential(nn.Linear(72, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x, ix):
        h = self.encode(x)
        return self.decode(
            torch.cat([h, h[ix[:, :3]].mean(1), h[ix[:, 3:9]].mean(1)], dim=1)
        ).flatten()


def load_model(f):
    net = NodeNet()
    with np.load(ROOT / f"weights/g{f}.npz") as z, torch.no_grad():
        for i, param in enumerate(net.parameters()):
            param.copy_(torch.from_numpy(z[f"w{i}"]))
        return net.eval(), z["w8"], z["w9"], float(z["cut"])


@torch.inference_mode()
def predict(obs, mask, model):
    net, center, sd, cut = model
    d = extract(obs, mask)
    x = np.clip((d["X"] - center) / sd, -6, 6)
    score = net(torch.from_numpy(x), torch.from_numpy(d["ix"]).long()).numpy()
    ok = d["edge"] >= 2.6
    return pd.DataFrame(
        dict(
            x=d["P"][:, 0],
            y=d["P"][:, 1],
            score=score,
            usable=ok,
            called=ok & (score >= cut),
        )
    )
