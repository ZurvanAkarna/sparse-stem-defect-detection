"""Pin the authors' source and weights. Import definitions without running training."""

import ast
import hashlib
import io

import numpy as np
import torch
from scipy import ndimage as nd
from torch import nn  # noqa: F401
from torch.nn import functional as F  # noqa: F401
from torch.nn import init  # noqa: F401

from inputs import asset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = asset("FSHNet/net_params_200.pkl")
# The upstream scripts also contain training code and file I/O at top level. Only the named definitions are imported.
layer_num, block_size, model_flag, feature_mode = 5, 8, True, "loG"


scope = dict(globals())


def definitions(filename, names):
    path = filename
    tree = ast.parse(asset("FSHNet/" + filename).decode())
    nodes = [
        v
        for v in tree.body
        if isinstance(v, (ast.ClassDef, ast.FunctionDef)) and v.name in names
    ]
    assert {v.name for v in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)


definitions("Util.py", ["fft_filter", "fft_filter_prior_input", "standardize_numpy"])
definitions(
    "STEM-Prior-Init.py", ["ResidualModule", "EncoderDecoder", "Extract", "Ours"]
)
assert (
    hashlib.sha256(checkpoint).hexdigest()
    == "da28277fa1191ad205149528ccd646be651e8d7757168b35147710ff78bb5e45"
)
Ours = scope["Ours"]
fft_filter = scope["fft_filter"]
fft_filter_prior_input = scope["fft_filter_prior_input"]
standardize_numpy = scope["standardize_numpy"]
net = Ours()
state_dict = torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True)
net.load_state_dict(
    {key.removeprefix("module."): v for key, v in state_dict.items()}, strict=True
)
net = net.to(device).eval()

LOWPASS = (
    np.add.outer((np.arange(1024) - 512) ** 2, (np.arange(1024) - 512) ** 2) <= 150**2
)


def prior_input_filter(inputs):
    """Vectorized upstream fft_filter_prior_input: radius-150 low-pass of the summed channel spectra."""
    result = []
    for stack in inputs:
        spectrum = np.fft.fftshift(np.fft.fft2(stack), axes=(-2, -1)).sum(0)
        result.append(np.abs(np.fft.ifft2(np.fft.ifftshift(spectrum * LOWPASS))))
    return np.stack(result)


probe_rng = np.random.default_rng(1)
probe = np.where(
    probe_rng.random((1, 4, 1024, 1024)) < 0.02,
    probe_rng.normal(size=(1, 4, 1024, 1024)),
    0.0,
)
with np.errstate(divide="ignore"):
    assert np.allclose(
        prior_input_filter(probe), fft_filter_prior_input(probe), rtol=1e-6, atol=1e-9
    )
del probe
print(
    "Released FSHNet (epoch 200) loaded strictly on",
    device,
    "| vectorized prior filter matches upstream",
)


@torch.inference_mode()
def fshnet_forward(stacks):
    """stacks: (b, 4, 1024, 1024) standardized samples on FSHNet's 2× grid, zero where unmeasured.
    Returns (b, 512, 512) in the same standardized units, which is the network's training target."""
    with np.errstate(divide="ignore"):
        prior = standardize_numpy(fft_filter(stacks))
        prior_input = (
            stacks.sum(1) + standardize_numpy(prior_input_filter(stacks))
        ) / 2
    as_tensor = lambda a: torch.from_numpy(
        np.ascontiguousarray(a, dtype=np.float32)
    ).to(device)
    result = []
    for i in range(len(stacks)):
        _, _, output = net(
            as_tensor(stacks[i]), as_tensor(prior[i]), as_tensor(prior_input[i])
        )
        result.append(output.squeeze().float().cpu().numpy())
    return np.stack(result)


def fshnet_native(obs, mask, seed):
    rng = np.random.default_rng(seed)
    stacks, scales = [], []
    for qy in (0, 512):
        for qx in (0, 512):
            o = obs[qy : qy + 512, qx : qx + 512]
            m = mask[qy : qy + 512, qx : qx + 512]
            rows, cols = np.nonzero(m)
            mu, sd = o[m].mean(), o[m].std()
            # Native pixel (y, x) covers fine pixels 2y..2y+1 and 2x..2x+1 of the bicubic 2× grid.
            fy = 2 * rows + rng.integers(0, 2, rows.size)
            fx = 2 * cols + rng.integers(0, 2, cols.size)
            # Deal the samples of each fine 8 × 8 block to the four channels in turn.
            cell = (fy // 8) * 128 + fx // 8
            order = np.lexsort((rng.random(cell.size), cell))
            sorted_cell = cell[order]
            first = np.r_[0, np.flatnonzero(np.diff(sorted_cell)) + 1]
            rank = np.arange(cell.size) - np.repeat(
                first, np.diff(np.r_[first, cell.size])
            )
            channel = np.empty(cell.size, int)
            channel[order] = (rank + rng.integers(0, 4, 128 * 128)[sorted_cell]) % 4
            stack = np.zeros((4, 1024, 1024))
            stack[channel, fy, fx] = (o[rows, cols] - mu) / sd
            stacks.append(stack)
            scales.append((mu, sd))
    tiles = [
        t * sd + mu for t, (mu, sd) in zip(fshnet_forward(np.stack(stacks)), scales)
    ]
    return np.block([[tiles[0], tiles[1]], [tiles[2], tiles[3]]])


def fshnet_halfres(obs, mask, channels):
    """Full-field adapter: the whole native frame is the network input, so the 512 output is half resolution."""
    mu, sd = obs[mask].mean(), obs[mask].std()
    stack = np.where(channels, (obs - mu) / sd, 0.0)[None]
    half = fshnet_forward(stack)[0]
    yy, xx = np.mgrid[:1024, :1024]
    return nd.map_coordinates(half, [yy / 2, xx / 2], order=1, mode="nearest") * sd + mu
