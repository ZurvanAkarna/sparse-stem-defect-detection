"""Adaptive joint detector for bright, resolved, periodic atomic columns."""

from inputs import FitError
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy import sparse
from scipy.optimize import minimize, nnls
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits


def mad(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def auto_grid(img, mask, groups):
    """Infer a primitive reciprocal pair, then fold measured pixels into a cell."""
    h, w = img.shape
    taper = np.outer(np.hanning(h), np.hanning(w))
    f = np.abs(np.fft.fftshift(np.fft.fft2(img * taper)))
    yy, xx = np.indices(f.shape)
    u, v = xx - w // 2, yy - h // 2
    band = (
        (np.hypot(u, v) > 5)
        & (np.hypot(u / w, v / h) < 0.34)
        & ((v > 0) | ((v == 0) & (u > 0)))
    )
    peaks = np.argwhere(band & (f == ndi.maximum_filter(f, 5)))
    peaks = sorted(peaks, key=lambda p: -f[tuple(p)])
    pair = []
    for j, i in peaks[:32]:
        if f[j, i] < 8 * np.median(f[band]):
            break
        q = np.array([i - w // 2, j - h // 2], float)
        patch = np.log(f[j - 1 : j + 2, i - 1 : i + 2] + 1e-20)
        for k, r in enumerate([patch[1, :], patch[:, 1]]):
            q[k] += np.clip(
                0.5 * (r[0] - r[2]) / (r[0] - 2 * r[1] + r[2] - 1e-15), -0.5, 0.5
            )
        q /= np.array([w, h])
        if not pair or abs(q @ pair[0]) < 0.87 * np.linalg.norm(q) * np.linalg.norm(
            pair[0]
        ):
            pair.append(q)
        if len(pair) == 2:
            break
    if len(pair) != 2:
        raise FitError("No reliable nonparallel FFT peaks.")
    G = np.stack(pair)
    y, x = np.where(mask)
    bins = 64
    phase = np.floor((np.column_stack((x, y)) @ G.T % 1) * bins).astype(int)
    key = phase[:, 0] * bins + phase[:, 1]

    def fold(values):
        return ndi.gaussian_filter(
            np.bincount(key, weights=values, minlength=bins * bins).reshape(bins, bins),
            2,
            mode="wrap",
        )

    cell = fold(img[mask]) / np.maximum(fold(None), 1e-9)
    candidates = np.argwhere(cell == ndi.maximum_filter(cell, 9, mode="wrap"))
    chosen = sorted(candidates, key=lambda p: -cell[tuple(p)])[:groups]
    if len(chosen) < groups:
        raise FitError("Too few motif peaks. Check groups or supply sites.")
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]]) @ G.T
    i, j = np.mgrid[
        tuple(
            slice(int(np.floor(z)) - 2, int(np.ceil(t)) + 2)
            for z, t in zip(corners.min(0), corners.max(0))
        )
    ]
    cells = np.column_stack((i.ravel(), j.ravel()))
    pts = np.vstack([(cells + (p + 0.5) / bins) @ np.linalg.inv(G).T for p in chosen])
    use = ((pts >= 0) & (pts < [w, h])).all(1)
    return pts[use], np.repeat(np.arange(groups), len(cells))[use], G


def spacing(P):
    return cKDTree(P).query(P, k=2)[0][:, 1]


def fit_profile(xy, z, P, s, d, rng):
    """Robust Gauss–Newton fit for heights, widths, background and affine shift."""
    K = s.max() + 1
    take = rng.choice(len(z), min(len(z), 48000), replace=False)
    x, y = xy[take].T
    target = z[take]
    U = np.column_stack([np.ones(len(P)), (P - P.mean(0)) / np.ptp(P, axis=0).clip(1)])
    Q = P.copy()
    sigma = np.full(K, 0.24 * d)
    for it in range(9):
        idx = cKDTree(Q).query(xy[take], k=5)[1]
        r = xy[take, None, :] - Q[idx]
        rr = (r * r).sum(2) / sigma[s[idx]] ** 2
        g = np.exp(-0.5 * rr)
        A = np.column_stack(
            [np.ones(len(x))] + [(g * (s[idx] == k)).sum(1) for k in range(K)]
        )
        beta = np.linalg.lstsq(A, target, rcond=None)[0]
        e = target - A @ beta
        H = g * beta[1:][s[idx]]
        deriv = [(H * rr * (s[idx] == k)).sum(1) for k in range(K)]
        J = np.column_stack(
            [
                A,
                *deriv,
                *[
                    (H * r[:, :, j] / sigma[s[idx]] ** 2 * U[idx, l]).sum(1)
                    for j in range(2)
                    for l in range(3)
                ],
            ]
        )
        a = np.sqrt(np.minimum(1, 1.8 * max(mad(e), 1e-6) / (abs(e) + 1e-10)))
        step = np.linalg.lstsq(J * a[:, None], e * a, rcond=None)[0]
        sigma = np.clip(
            sigma * np.exp(np.clip(step[K + 1 : 2 * K + 1], -0.2, 0.2)),
            0.07 * d,
            0.44 * d,
        )
        Q += np.clip(U @ step[-6:].reshape(2, 3).T, -0.12 * d, 0.12 * d)
    if np.any(beta[1:] <= 0) or np.any((sigma <= 0.071 * d) | (sigma >= 0.439 * d)):
        raise FitError(
            "Unresolved profile or width at bound. Inspect the lattice and contrast."
        )
    return Q, sigma, beta


def photometry(xy, z, P, s, d, sigma, beta):
    """Estimate smooth nuisance fields, empirical variance and joint site amplitudes."""
    n = len(P)
    idx = cKDTree(P).query(xy, k=5)[1]
    owner = idx[:, 0]

    def kernel(Q):
        return np.exp(
            -0.5 * ((xy[:, None, :] - Q[idx]) ** 2).sum(2) / sigma[s[idx]] ** 2
        )

    g = kernel(P)
    height = beta[1:][s]
    pred = beta[0] + (g * height[idx]).sum(1)
    resid = z - pred
    scale = max(mad(resid), 1e-6)
    clipped = np.clip(resid, -2.5 * scale, 2.5 * scale)
    dist, nb = cKDTree(P).query(P, k=min(n, 49))
    nb = nb[:, 1:]
    weights = np.exp(-0.5 * (dist[:, 1:] / (2.5 * d)) ** 2)

    def pool(v):
        return (weights * np.bincount(owner, v, minlength=n)[nb]).sum(1)

    bg = pool(clipped) / np.maximum(pool(np.ones(len(z))), 1)
    grad = (xy - P[owner]) * (g[:, 0] * height[owner] / sigma[s[owner]] ** 2)[:, None]
    shifts = []
    for a in grad.T:
        shifts.append(pool(a * (clipped - bg[owner])) / (pool(a * a) + 1e-9))
    Q = P + np.clip(np.column_stack(shifts), -0.15 * d, 0.15 * d)
    g = kernel(Q)
    baseline = beta[0] + bg[owner]
    mu = baseline + (g * height[idx]).sum(1)
    # Robust variance versus predicted intensity, with a nonnegative slope.
    levels = np.quantile(mu, np.linspace(0, 1, 13))
    knots = []
    for low, high in zip(levels, levels[1:]):
        sel = (mu >= low) & (mu < high)
        if sel.sum() > 30:
            knots.append([np.median(mu[sel]), mad((z - mu)[sel]) ** 2])
    if len(knots) < 3:
        raise FitError("Insufficient intensity variation.")
    t, v = np.array(knots).T
    floor, slope = nnls(np.c_[np.ones(len(t)), t - t.min()], v)[0]
    var = np.maximum(floor + slope * (mu - t.min()), max(0.1 * np.median(v), 1e-10))
    row = np.arange(0, idx.size + 1, idx.shape[1])
    B = sparse.csr_matrix(
        ((g / np.sqrt(var[:, None])).ravel(), idx.ravel(), row), shape=(len(z), n)
    )
    gram = (B.T @ B).tocsr()
    info = gram.diagonal()
    # Nearly unmeasured sites are anchored weakly to the intact baseline.
    ridge = np.median(info) * 1e-5
    D = info + ridge
    H = gram + sparse.diags(np.full(n, ridge))
    rhs = B.T @ ((z - baseline) / np.sqrt(var)) + ridge * height
    del B, g, grad
    amplitude, code = cg(H, rhs, M=sparse.diags(1 / D), rtol=1e-7, maxiter=180)
    if code:
        raise FitError("Joint amplitude solver did not converge.")
    # Second-order approximation to diagonal inverse information, conditional on geometry.
    off = gram - sparse.diags(info)
    overlap = (off.multiply(off) @ (1 / D)) / D
    se = np.sqrt((1 + overlap) / D)
    meta = dict(
        noise_variance_at_anchor=float(floor),
        noise_slope=float(slope),
        noise_anchor=float(t.min()),
        rms_shift=float(np.sqrt(np.mean(((Q - P) ** 2).sum(1)))),
        residual_scale=float(scale),
    )
    return Q, amplitude, se, info, overlap, meta


def populations(a, se):
    """Compare intact, intact+empty, intact+dim and three-state models by BIC."""
    norm = np.median(a)
    if norm <= 0:
        raise FitError("Positive column contrast required.")
    x, u = a / norm, se / norm
    fits = []
    for dim, empty in [(False, False), (False, True), (True, False), (True, True)]:

        def evaluate(p, detail=False):
            centers = [p[0]] + ([p[3]] if dim else []) + ([0.0] if empty else [])
            logits = np.r_[0.0, p[3 + int(dim) :]]
            lp = logits - logsumexp(logits)
            variance = (p[1] * u) ** 2 + p[2] ** 2
            ll = lp - 0.5 * (
                np.log(variance[:, None])
                + (x[:, None] - centers) ** 2 / variance[:, None]
            )
            total = logsumexp(ll, axis=1)
            if detail:
                return np.array(centers), np.exp(lp), np.exp(ll - total[:, None])
            return -total.sum()

        bounds = (
            [(0.65, 1.35), (0.45, 2.5), (0.0001, 0.4)]
            + ([(0.1, 0.90)] if dim else [])
            + [(-16, 0)] * (dim + empty)
        )
        init = (
            [1.0, 1.0, 0.04]
            + ([0.5] if dim else [])
            + ([-3.0] if dim else [])
            + ([-6.0] if empty else [])
        )
        opt = minimize(
            evaluate, init, bounds=bounds, method="L-BFGS-B", options=dict(maxiter=120)
        )
        if not opt.success:
            continue
        means, pi, R = evaluate(opt.x, True)
        if pi[0] <= 0.5 or (dim and (means[1] >= means[0] or pi[1] * len(x) < 5)):
            continue
        bic = 2 * opt.fun + len(opt.x) * np.log(len(x))
        fits.append((bic, dim, empty, means, pi, R, opt.x))
    if not fits:
        raise FitError("No stable majority-intact mixture.")
    fits.sort(key=lambda t: t[0])
    bic, dim, empty, means, pi, R, p = fits[0]
    detail = dict(
        states=["intact"] + (["dim"] if dim else []) + (["empty"] if empty else []),
        means=(means * norm).tolist(),
        fractions=pi.tolist(),
        se_multiplier=float(p[1]),
        intrinsic_sd=float(p[2] * norm),
        bic_gap=float(fits[1][0] - bic) if len(fits) > 1 else None,
    )
    return R[:, 0], R[:, 1] if dim else 0.0, R[:, -1] if empty else 0.0, detail


def select_ef1(p_intact):
    """Label-free operating point: the posterior-ranked prefix with the highest plug-in expected F1."""
    flag = np.zeros(len(p_intact), bool)
    ids = np.flatnonzero(np.isfinite(p_intact))
    if not len(ids):
        return flag
    s = 1 - p_intact[ids]
    if not np.any(s > 0):
        return flag
    order = np.argsort(-s, kind="stable")
    expected = 2 * np.cumsum(s[order]) / (np.arange(1, len(ids) + 1) + s.sum())
    flag[ids[order[: int(np.argmax(expected)) + 1]]] = True
    return flag


@threadpool_limits.wrap(limits=1)
def detect(image, mask=None, seed=12):
    """Fit two periodic column families using only the supplied observations."""
    groups = 2
    a = np.asarray(image, float)
    if a.ndim != 2:
        raise FitError("Expected a two-dimensional image.")
    m = np.isfinite(a) if mask is None else np.asarray(mask)
    if (
        m.shape != a.shape
        or m.dtype != bool
        or not np.isfinite(a[m]).all()
        or m.sum() < 1000
    ):
        raise FitError("Use a Boolean mask with at least 1000 finite measured pixels.")
    y, x = np.where(m)
    center = np.median(a[m])
    unit = mad(a[m])
    if unit <= 0:
        raise FitError("No robust contrast. Supply a mask for unmeasured pixels.")
    z = (a[m] - center) / unit
    img = np.zeros_like(a)
    img[m] = z
    P, s, G = auto_grid(img, m, groups)
    if len(P) < 80 or np.min(np.bincount(s)) < 60 or np.any(np.ptp(P, axis=0) == 0):
        raise FitError("Need at least 80 sites and 60 per group in a 2D field.")
    sep = spacing(P)
    d = float(np.median(sep))
    if d < 3 or sep.min() < 0.45 * d:
        raise FitError("Unresolved or duplicate sites. Inspect geometry.")
    xy = np.c_[x, y]
    P, width, beta = fit_profile(xy, z, P, s, d, np.random.default_rng(seed))
    P, amp, se, info, overlap, meta = photometry(xy, z, P, s, d, width, beta)
    meta.update(
        scale=float(unit),
        center=float(center),
        spacing_px=d,
        width_px=width.tolist(),
        coverage=float(m.mean()),
        reciprocal=G.tolist(),
        populations={},
        warnings=[],
    )
    meta["noise_slope"] *= unit
    meta["noise_anchor"] = meta["noise_anchor"] * unit + center
    meta["noise_variance_at_anchor"] *= unit**2
    meta["residual_scale"] *= unit
    edge = np.minimum(P, np.array(a.shape[::-1]) - 1 - P).min(1)
    valid = (
        (edge > 1.5 * width[s])
        & (overlap < 0.5)
        & (se < 0.55 * beta[1:][s])
        & (info > 0)
    )
    post = np.full((3, len(P)), np.nan)
    for k in np.unique(s):
        use = (s == k) & valid
        if use.sum() < 60:
            valid[s == k] = False
            meta["warnings"].append(f"Group {k} has insufficient reliable sites.")
            continue
        intact, dim, empty, fit = populations(amp[use] * unit, se[use] * unit)
        post[0, use] = intact
        post[1, use] = dim
        post[2, use] = empty
        meta["populations"][str(k)] = fit
        if fit["bic_gap"] is not None and fit["bic_gap"] < 6:
            meta["warnings"].append(f"Group {k} has uncertain model selection.")
        if len(fit["states"]) == 1:
            meta["warnings"].append(f"Group {k} has no resolved minority population.")
    if not valid.any():
        raise FitError("No well-measured group. Inspect sampling and lattice.")
    flag = select_ef1(post[0])
    meta.update(
        calls=int(flag.sum()),
        excluded=int((~valid).sum()),
        estimated_fdp=float(post[0, flag].mean()) if flag.any() else None,
    )
    table = pd.DataFrame(
        dict(
            x=P[:, 0],
            y=P[:, 1],
            group=s,
            amplitude=amp * unit,
            conditional_se=se * unit,
            usable=valid,
            p_intact=post[0],
            p_dim=post[1],
            p_empty=post[2],
            called=flag,
            state=np.where(
                ~valid,
                "excluded",
                np.where(post[1] > post[2], "dim-like", "empty-like"),
            ),
        )
    )
    return table, meta
