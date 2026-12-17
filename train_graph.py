"""Train the six fixed operating points. Writes new checkpoints to trained/."""

import numpy as np
import torch
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from torch import nn

from graph import NodeNet, extract
from inputs import ROOT, TRAIN, VALID, image, labels
from sampling import RATES, observation


def graph_data(ids, f, role, masks=2):
    data = []
    for k in ids:
        a = image(k)
        L, _ = labels(k)
        for rep in range(1 if f == 1 else masks):
            obs, m, _ = observation(a, k, f, rep, role)
            d = extract(obs, m)
            dist, j = cKDTree(d["P"]).query(L)
            y = np.zeros(len(d["P"]), bool)
            y[j[dist <= 4]] = True
            data.append((d["X"], d["ix"], y, d["edge"] >= 2.6, len(L)))
    return data


def optimize_cut(scores, y, total):
    idx = np.argsort(-scores)
    s = scores[idx]
    tp = np.cumsum(y[idx])
    fp = np.arange(1, len(s) + 1) - tp
    f1 = 2 * tp / (total + tp + fp)
    ends = np.r_[s[1:] != s[:-1], True]

    return float(s[np.argmax(np.where(ends, f1, -1.0))])


def fit_graph(f, seed=1819):
    raw = graph_data(TRAIN, f, 1)
    valid = graph_data(VALID, f, 2)
    pool = np.vstack([d[0] for d in raw])
    center = pool.mean(0)
    sd = pool.std(0) + 1e-5

    def tensors(data):
        return [
            (
                torch.from_numpy(np.clip((x - center) / sd, -6, 6)),
                torch.from_numpy(ix).long(),
                torch.from_numpy(y).float(),
            )
            for x, ix, y, *_ in data
        ]

    batches = tensors(raw)
    test = tensors(valid)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net_g = NodeNet().cpu()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.0))
    opt = torch.optim.AdamW(net_g.parameters(), lr=0.003)
    history = []
    for epoch in range(30):
        net_g.train()
        for j in rng.permutation(len(batches)):
            x, ix, y = batches[j]
            loss = loss_fn(net_g(x, ix), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net_g.eval()
        with torch.no_grad():
            history.append(
                [
                    np.mean([loss_fn(net_g(x, ix), y).item() for x, ix, y in rows])
                    for rows in [batches, test]
                ]
            )
    with torch.no_grad():
        s = np.concatenate(
            [net_g(x, ix).numpy()[r[3]] for (x, ix, _), r in zip(test, valid)]
        )
    y = np.concatenate([r[2][r[3]] for r in valid])
    cuts = optimize_cut(s, y, sum(r[-1] for r in valid))
    arrays = [p.detach().numpy() for p in net_g.parameters()] + [center, sd]
    return {
        **{f"w{i}": v for i, v in enumerate(arrays)},
        "cut": cuts,
        "history": np.array(history),
        "val_scores": s,
        "val_y": y,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    target = ROOT / "trained"
    target.mkdir(exist_ok=True)
    with threadpool_limits(1):
        for f in RATES:
            print("Training", f, flush=True)
            np.savez_compressed(target / f"g{f}.npz", **fit_graph(f))
