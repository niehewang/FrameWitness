"""Coupled residual denoisers and differentiable five-frame probes.

The spatial estimator uses the center RGB frame. The temporal correction
receives all fifteen input channels and the three channels of that spatial
estimate. The correction and the estimate are added before quantization.
"""

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


SPATIAL_SEEDS = (11001, 11002)
TEMPORAL_SEEDS = tuple(range(12001, 12017))
CONTINUATION_SEEDS = tuple(range(13001, 13005))


def configure():
    """Set the reference CPU thread count and CUDA math options explicitly.

    These options affect the process. Importing the package leaves them alone.
    For the reference configuration set MKL_NUM_THREADS, OMP_NUM_THREADS and
    OPENBLAS_NUM_THREADS to 2 before starting Python.
    """
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class Residual(nn.Module):
    """Two convolutions with a scaled residual connection."""

    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(c, c, 3, padding=1),
        )

    def forward(self, x):
        return x + 0.2 * self.f(x)


class Local(nn.Module):
    """Use 3 channels for a spatial residual and 18 for a temporal correction."""

    def __init__(self, channels, blocks=3):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, 32, 3, padding=1),
            nn.ReLU(),
            *[Residual(32) for _ in range(blocks)],
            nn.Conv2d(32, 3, 3, padding=1),
        )

    def forward(self, x):
        return self.body(x.contiguous())


class Denoise(nn.Module):
    """Compose a spatial module b and an optional temporal module t.

    Arguments are shared by reference. Input is [N,5,3,H,W] in unit RGB.
    Output is the unclamped floating-point center estimate [N,3,H,W].
    """

    def __init__(self, b, t=None):
        super().__init__()
        self.b = b
        self.t = t

    def forward(self, x):
        c = x[:, 2]
        z = c + self.b(c)
        if self.t is None:
            return z
        return z + self.t(torch.cat((x.flatten(1, 2), z), dim=1))


def train(x, seed, steps, base=None, progress=None, directory=None, init=None):
    """Fit one new block and return (frozen_block, mean_square_loss_trace).

    Supply uint8 [N,192,192,5,3] training windows on the intended device.
    This layout permits two-dimensional indexing before conversion to float.
    With base=None a spatial residual is trained. Otherwise provide a frozen
    spatial residual and optionally a temporal initialization for continuation.
    The optimizer updates only the new block. The trace records every 20th
    loss. An optional callback receives ("training", model=..., iteration=...,
    loss=...). Set directory to an existing output directory to save the
    block's state dictionary as w<seed>.pt. By default there are no writes.

    Training resets the Torch generator to seed. Crop coordinates, sample
    selection and noise are drawn in that order on x.device.
    """
    if x.ndim != 5 or x.shape[1:] != (192, 192, 5, 3) or not len(x) or x.dtype != torch.uint8:
        raise ValueError("expected nonempty uint8 windows [N,192,192,5,3]")
    if steps <= 0:
        raise ValueError("steps must be positive")
    if init is not None and base is None:
        raise ValueError("continuation requires a spatial base")
    torch.manual_seed(seed)
    net = Local(3 if base is None else 18).to(x.device)
    if init is not None:
        net.load_state_dict(init.state_dict())
    model = Denoise(net) if base is None else Denoise(base, net)
    opt = torch.optim.Adam(net.parameters(), lr=0.00015 if init is not None else 0.0008)
    size = 48
    offsets = torch.arange(size, device=x.device)
    trace = []
    for i in range(steps):
        b = 12
        r = torch.randint(193 - size, (b, 1, 1), device=x.device) + offsets[None, :, None]
        c = torch.randint(193 - size, (b, 1, 1), device=x.device) + offsets[None, None, :]
        idx = torch.randint(len(x), (b, 1, 1), device=x.device)
        clip = x[idx, r, c].permute(0, 3, 4, 1, 2).contiguous().float() / 255
        if i % 2:
            clip = clip.flip(-1)
        if i % 4 >= 2:
            clip = clip.flip(1)
        noisy = (clip + torch.randn_like(clip) * (25 / 255)).clamp(0, 1)
        loss = F.mse_loss(model(noisy), clip[:, 2])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i + 1 == int(0.8 * steps):
            opt.param_groups[0]["lr"] *= 0.25
        if (i + 1) % 20 == 0:
            trace.append(float(loss.detach()))
        if (i + 1) % 500 == 0 or i + 1 == steps:
            if not (torch.isfinite(loss) and all(map(math.isfinite, trace))):
                raise FloatingPointError("non-finite training loss")
            if progress is not None:
                progress("training", model=seed, iteration=i + 1, loss=float(loss.detach()))
    if directory is not None:
        with (Path(directory) / f"w{seed}.pt").open("xb") as f:
            torch.save(net.state_dict(), f)
    return net.eval().requires_grad_(False), trace


def fit_controlled(x, progress=None, directory=None):
    """Fit the two bases, sixteen corrections and four continuations.

    Returns 42 model combinations and loss traces keyed by initialization
    seed. Training uses 48,000 optimizer updates in total. This is an explicit
    full training call. It is never part of the synthetic test suite.
    """
    losses = {}

    def fit(seed, steps, base=None, init=None):
        net, losses[seed] = train(x, seed, steps, base, progress, directory, init)
        return net

    bases = [fit(seed, 3000) for seed in SPATIAL_SEEDS]
    temporal = [fit(seed, 2500, bases[0]) for seed in TEMPORAL_SEEDS]
    continued = [
        fit(seed, 500, bases[0], temporal[i])
        for i, seed in enumerate(CONTINUATION_SEEDS)
    ]
    return assemble(bases, temporal + continued), losses


def assemble(bases, temporal):
    """Cross frozen blocks in seed order, preserving the two spatial controls.

    b0t0 through b0t3 are owners. Indices 4 through 7 are calibration blocks,
    8 through 15 are independently initialized alternatives, and 16 through
    19 are continuations of blocks 0 through 3. s0 and s1 have no correction.
    """
    if len(bases) != 2 or len(temporal) != 20:
        raise ValueError("expected two bases and twenty corrections in seed order")
    models = {
        f"b{b}t{i}": Denoise(base, net)
        for b, base in enumerate(bases)
        for i, net in enumerate(temporal)
    }
    models.update({f"s{b}": Denoise(base) for b, base in enumerate(bases)})
    return models


def make_pairs(clean, owner, mode, seed, amplitude=20, nsteps=6):
    """Return interleaved +/- queries and the signed RGB target.

    The input is floating-point [N,5,3,H,W] in unit RGB, with both dimensions
    divisible by eight. The target weights are [N,3,H,W]. A full 128-square
    crop has 256 equal-area tiles, split evenly between the two signs.

    far optimizes frame 4, suffix frames 3 and 4, and both frames 0 and 4.
    random uses unoptimized symmetric signs at frame 4. refresh draws new
    noise on all noncentral frames. Only the first three modes need an owner.
    They require gradients with respect to the perturbation on that owner.
    No candidate model participates in the optimization.
    """
    if clean.ndim != 5 or clean.shape[1:3] != (5, 3) or not clean.is_floating_point():
        raise ValueError("expected float RGB [N,5,3,H,W]")
    b, _, _, h, w = clean.shape
    if not min(b, h, w) or h % 8 or w % 8:
        raise ValueError("expected nonempty clips and dimensions divisible by eight")
    if mode not in ("far", "suffix", "both", "random", "refresh"):
        raise ValueError(f"unknown probe mode {mode}")
    gen = torch.Generator(device=clean.device).manual_seed(seed)
    inp = clean * 255
    # This second noise draw also occurs for modes that do not use refresh.
    # Keeping the draw preserves the same target and random signs across modes.
    x = (inp + 25 * torch.randn(inp.shape, device=clean.device, generator=gen)).round().clamp(0, 255)
    refresh = (inp + 25 * torch.randn(inp.shape, device=clean.device, generator=gen)).round().clamp(0, 255)
    refresh[:, 2] = x[:, 2]
    count = h * w // 64
    ranks = torch.rand(b, count, generator=gen, device=clean.device).argsort(1)
    signs = (ranks < count // 2).float() * 2 - 1
    target = signs.reshape(b, 1, h // 8, w // 8).repeat_interleave(8, -2).repeat_interleave(8, -1)
    target = target * torch.tensor([0.299, 0.587, 0.114], device=clean.device).view(1, 3, 1, 1)
    if mode == "refresh":
        return torch.stack((x, refresh), 1).flatten(0, 1) / 255, target

    mask = torch.zeros_like(x)
    mask[:, 4] = 1
    if mode == "suffix":
        mask[:, 3] = 1
    elif mode == "both":
        mask[:, 0] = 1
    bound = torch.minimum(x, 255 - x).clamp_max(amplitude) * mask
    if mode == "random":
        perturbation = bound * torch.randn(x.shape, device=clean.device, generator=gen).sign()
    else:
        if owner is None:
            raise ValueError("optimized probes require an accessible owner")
        perturbation = torch.zeros_like(x)
        for _ in range(nsteps):
            perturbation.requires_grad_()
            plus, minus = owner(torch.cat((x + perturbation, x - perturbation)) / 255).chunk(2)
            grad, = torch.autograd.grad(((plus - minus) * target).sum(), perturbation)
            perturbation = (perturbation + 5 * grad.sign()).clamp(-bound, bound).detach()
    if not torch.isfinite(perturbation).all() or perturbation.abs().max() > amplitude:
        raise FloatingPointError("invalid bounded perturbation")
    pairs = torch.stack((x + perturbation, x - perturbation), 1).flatten(0, 1) / 255.0
    if not torch.equal(pairs[::2, 2], pairs[1::2, 2]):
        raise RuntimeError("unaligned center frames")
    if mode in ("far", "random") and not torch.equal(pairs[::2, :4], pairs[1::2, :4]):
        raise RuntimeError("unaligned four-frame prefixes")
    return pairs, target


def render(model, pairs):
    """Evaluate all five timestamps with endpoint replication, then quantize.

    The network returns the raw center estimate for each shifted window.
    Returns a CPU uint8 array [Q,5,H,W,3] in query order, even for CUDA input.
    """
    n, _, _, h, w = pairs.shape
    data = pairs[:, [0, 0, 0, 1, 2, 3, 4, 4, 4]]
    x = torch.cat([data[:, i:i + 5] for i in range(5)])
    with torch.no_grad():
        y = torch.cat([model(t) for t in x.split(16)]).clamp(0, 1)
    rgb = (255 * y).round().byte().reshape(5, n, 3, h, w)
    return rgb.permute(1, 0, 3, 4, 2).contiguous().cpu().numpy()
