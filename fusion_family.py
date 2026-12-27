"""Independent fusion on a frozen three-frame FastDVDnet front.

Load A and B with fastdvd_adapter.load_pair. Call fresh(A, seed) for an
untrained fusion and swap_front(model, B) to replace the temporal front.
train(windows, A, TrainConfig(seed, steps)) fits only the new fusion. Pass
init=previous to start a new segment from a private copy with a fresh Adam.
Checkpoints support continuation, not exact optimizer resumption.

FastDVDnet by Tassano, Delon and Veit
https://github.com/m-tassano/fastdvdnet/tree/c8fdf6182a0340e89dd18f5df25b47337cbede6f
Only the public three-frame interface is required. No upstream source or
weights are embedded here.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import hashlib
import io
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from framewitness.fastdvd_adapter import SIGMA


def _seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("expected a nonnegative integer seed below 2**63")
    return seed


@dataclass(frozen=True)
class TrainConfig:
    """Initial learning rate is 8e-4 for a new fit and 1.5e-4 for continuation."""

    seed: int
    steps: int
    batch_size: int = 12
    crop: int = 48
    lr: float | None = None
    zero_last: bool = False
    record_every: int = 20
    checkpoint_every: int = 0

    def __post_init__(self):
        _seed(self.seed)
        for v in (self.steps, self.batch_size, self.crop, self.record_every):
            if type(v) is not int or v < 1:
                raise ValueError("steps, batch_size, crop and record_every must be positive integers")
        if self.crop % 4 or self.crop < 8:
            raise ValueError("use a crop divisible by four and at least eight")
        if type(self.zero_last) is not bool:
            raise ValueError("zero_last must be boolean")
        if type(self.checkpoint_every) is not int or self.checkpoint_every < 0:
            raise ValueError("checkpoint_every must be a nonnegative integer")
        if self.lr is not None and (not math.isfinite(self.lr) or self.lr <= 0):
            raise ValueError("lr must be positive and finite")


def _state_hash(module):
    """Include BN moments and counters as well as parameters."""
    h = hashlib.sha256()
    for name, item in sorted(module.state_dict().items()):
        if item.is_floating_point() and not torch.isfinite(item).all():
            raise FloatingPointError(f"nonfinite tensor {name}")
        h.update(repr((name, tuple(item.shape), str(item.dtype))).encode())
        h.update(item.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _layout(module):
    return {key: (tuple(t.shape), t.dtype) for key, t in module.state_dict().items()}


def _new_block(original, seed, zero_last):
    """Use only the public constructor and template shape metadata."""
    if not (isinstance(getattr(original, "temp1", None), nn.Module)
            and isinstance(getattr(original, "temp2", None), nn.Module)):
        raise TypeError("fresh initialization needs a full two-stage reference")
    if type(zero_last) is not bool:
        raise ValueError("zero_last must be boolean")
    template = original.temp2
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(_seed(seed))
        with torch.device("cpu"):
            block = type(template)(num_input_frames=3)
        if block is template or _layout(block) != _layout(template):
            raise ValueError("new triplet architecture does not match the template")
        for layer in block.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.BatchNorm2d):
                if not layer.track_running_stats:
                    raise ValueError("a BN layer lacks running statistics")
                # Reset gamma, beta, running mean, running variance and count.
                layer.reset_parameters()
            elif list(layer.parameters(recurse=False)) or list(layer.buffers(recurse=False)):
                raise TypeError(f"no explicit initialization for {type(layer).__name__}")
        if zero_last:
            head = getattr(block, "outc", None)
            convs = [m for m in head.modules() if isinstance(m, nn.Conv2d)] if head is not None else []
            if not convs or convs[-1].out_channels != 3:
                raise ValueError("cannot identify a final RGB convolution in outc")
            nn.init.zeros_(convs[-1].weight)
            if convs[-1].bias is not None:
                nn.init.zeros_(convs[-1].bias)
    return block


def _front(source):
    first = getattr(source, "temp1", source)
    if not isinstance(first, nn.Module):
        raise TypeError("expected an original model or a triplet front")
    return first


_CONSTRUCTION = object()


class FusionModel(nn.Module):
    """Sliding temporal triplets followed by a separately initialized fusion.

    All public constructors return isolated models in evaluation mode with
    frozen parameters. Gradients still flow to the five input frames.
    """

    def __init__(self, front, block, seed, zero_last, *, _key):
        if _key is not _CONSTRUCTION:
            raise TypeError("construct with fresh, swap_front or load_checkpoint")
        super().__init__()
        self.temp1 = copy.deepcopy(_front(front)).eval().requires_grad_(False)
        self.temp1.zero_grad(set_to_none=True)
        anchor = next(self.temp1.parameters(), None)
        self.temp2 = block if anchor is None else block.to(anchor.device)
        self.temp2.zero_grad(set_to_none=True)
        self.origin_seed = seed
        self.zero_last = zero_last
        self.history = ()
        self.eval().requires_grad_(False)

    def train(self, mode=True):
        """Switch only the fusion stage. The triplet front remains in eval mode."""
        if not isinstance(mode, bool):
            raise ValueError("mode must be boolean")
        self.training = mode
        self.temp1.eval().requires_grad_(False)
        self.temp2.train(mode)
        return self

    def _triplets(self, clips):
        if clips.ndim != 5 or clips.shape[1:3] != (5, 3) or not len(clips):
            raise ValueError("expected nonempty [N,5,3,H,W] clips")
        if not clips.is_floating_point():
            raise TypeError("expected floating-point RGB clips")
        if any(m.training for m in self.temp1.modules()) or any(p.requires_grad for p in self.temp1.parameters()):
            raise RuntimeError("front must stay frozen and in evaluation mode")
        n, _, _, h, w = clips.shape
        bottom, right = (-h) % 4, (-w) % 4
        if min(h - bottom, w - right) <= 0:
            raise ValueError("clip too small for reflection padding")
        frames = clips.flatten(1, 2)
        if bottom or right:
            frames = F.pad(frames, (0, right, 0, bottom), mode="reflect")
        sigma = frames.new_full((n, 1, h + bottom, w + right), SIGMA)
        frames = frames.split(3, dim=1)
        estimates = tuple(self.temp1(*frames[j:j + 3], sigma) for j in range(3))
        return estimates, sigma

    def estimates(self, clips):
        """Raw front estimates at times 1, 2 and 3 as [N,3,3,H,W]."""
        h, w = clips.shape[-2:]
        outputs, _ = self._triplets(clips)
        return torch.stack([a[..., :h, :w] for a in outputs], dim=1)

    def forward(self, clips):
        """Return raw center RGB. Clip or quantize only after this call."""
        h, w = clips.shape[-2:]
        estimates, sigma = self._triplets(clips)
        return self.temp2(*estimates, sigma)[..., :h, :w]


def fresh(original, seed, zero_last=False):
    """Reuse only the existing front weights. Draw every fusion kernel anew."""
    block = _new_block(original, seed, zero_last)
    return FusionModel(original, block, seed, zero_last, _key=_CONSTRUCTION)


def swap_front(model, front):
    """Return an isolated copy of the same fusion on a replacement front."""
    if not isinstance(model, FusionModel):
        raise TypeError("expected an independently initialized FusionModel")
    if _layout(_front(front)) != _layout(model.temp1):
        raise ValueError("incompatible front architecture")
    result = FusionModel(front, copy.deepcopy(model.temp2), model.origin_seed,
                         model.zero_last, _key=_CONSTRUCTION)
    result.history = copy.deepcopy(model.history)
    return result


def save_checkpoint(model, path):
    """Write a new fusion-only checkpoint and return its SHA-256 digest."""
    if not isinstance(model, FusionModel):
        raise TypeError("expected a FusionModel")
    payload = {
        "format": "fusion-block-1",
        "origin_seed": model.origin_seed,
        "zero_last": model.zero_last,
        "front_hash": _state_hash(model.temp1),
        "fusion_hash": _state_hash(model.temp2),
        "history": list(model.history),
        "state": {k: v.detach().cpu().clone() for k, v in model.temp2.state_dict().items()},
    }
    stream = io.BytesIO()
    torch.save(payload, stream)
    data = stream.getvalue()
    with Path(path).open("xb") as dest:
        dest.write(data)
    return hashlib.sha256(data).hexdigest()


def load_checkpoint(original, path, expected_sha256=None):
    """Restore on the recorded front. Use swap_front to change fronts explicitly."""
    data = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("checkpoint SHA-256 mismatch")
    obj = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    keys = {"format", "origin_seed", "zero_last", "front_hash", "fusion_hash", "history", "state"}
    if not isinstance(obj, dict) or set(obj) != keys or obj["format"] != "fusion-block-1":
        raise ValueError("expected a fusion-family checkpoint")
    model = fresh(original, obj["origin_seed"], obj["zero_last"])
    if _state_hash(model.temp1) != obj["front_hash"]:
        raise ValueError("wrong checkpoint front")
    expected = _layout(model.temp2)
    if not isinstance(obj["state"], dict) or expected.keys() != obj["state"].keys():
        raise ValueError("unexpected fusion tensors")
    for name, tensor in obj["state"].items():
        if not isinstance(tensor, torch.Tensor) or (tuple(tensor.shape), tensor.dtype) != expected[name]:
            raise ValueError(f"invalid fusion tensor {name}")
    model.temp2.load_state_dict(obj["state"], strict=True)
    if _state_hash(model.temp2) != obj["fusion_hash"]:
        raise ValueError("fusion state digest mismatch")
    if not isinstance(obj["history"], list):
        raise ValueError("invalid segment history")
    model.history = tuple(obj["history"])
    return model


def _batch(x, cfg, generator, iteration):
    sample = (cfg.batch_size, 1, 1)
    offsets = torch.arange(cfg.crop, device=x.device)

    def starts(n):
        return torch.randint(n, sample, generator=generator, device=x.device)

    rows = starts(x.shape[1] - cfg.crop + 1) + offsets[None, :, None]
    cols = starts(x.shape[2] - cfg.crop + 1) + offsets[None, None, :]
    clean = x[starts(len(x)), rows, cols].permute(0, 3, 4, 1, 2).contiguous().float() / 255
    if iteration % 2:
        clean = clean.flip(-1)
    if iteration % 4 >= 2:
        clean = clean.flip(1)
    noise = torch.randn(clean.shape, device=x.device, generator=generator, dtype=clean.dtype)
    return (clean + noise * SIGMA).clamp(0, 1), clean[:, 2]


def train(x, original, config, *, init=None, progress=None, directory=None):
    """Fit a new fusion or continue a private copy with a new optimizer.

    Input windows are uint8 [N,H,W,5,3] on the intended device. A new fit
    requires a full reference. A continuation also accepts a replacement
    triplet front. Returns (frozen_model, current_loss_trace). An optional
    directory receives a final checkpoint and requested periodic checkpoints.
    Existing files are never overwritten.
    """
    if not isinstance(config, TrainConfig):
        raise TypeError("expected a TrainConfig")
    if x.dtype != torch.uint8 or x.ndim != 5 or x.shape[-2:] != (5, 3) or not len(x):
        raise ValueError("expected nonempty uint8 [N,H,W,5,3] windows")
    if min(x.shape[1:3]) < config.crop:
        raise ValueError("windows smaller than configured crop")
    if directory is not None and not Path(directory).is_dir():
        raise NotADirectoryError(directory)
    if init is not None and config.zero_last:
        raise ValueError("zero_last applies only to fresh initialization")
    if init is None:
        model = fresh(original, config.seed, config.zero_last)
    else:
        model = swap_front(init, original)
    model.to(x.device).train()
    model.temp2.requires_grad_(True)
    before = _state_hash(model.temp1)
    generator = torch.Generator(device=x.device).manual_seed(config.seed)
    lr = config.lr if config.lr is not None else (0.00015 if init is not None else 0.0008)
    optimizer = torch.optim.Adam(model.temp2.parameters(), lr=lr)
    trace, loss_steps = [], []
    segment = dict(config=asdict(config), initial_lr=lr, front_hash=before,
                   initial_fusion_hash=_state_hash(model.temp2), loss=trace, loss_steps=loss_steps)
    if init is None and config.zero_last:
        # Validate the residual convention in eval mode without advancing BN.
        model.eval()
        with torch.no_grad():
            probe = x[:1, :config.crop, :config.crop].permute(0, 3, 4, 1, 2).contiguous().float() / 255
            if not torch.equal(model(probe), model.estimates(probe)[:, 1]):
                raise ValueError("zero output layer did not preserve the center triplet estimate")
        model.train()
    previous = model.history
    for i in range(config.steps):
        step = i + 1
        noisy, center = _batch(x, config, generator, i)
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(noisy), center)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at step {step}")
        loss.backward()
        optimizer.step()
        if step == int(.8 * config.steps):
            optimizer.param_groups[0]["lr"] *= .25
        periodic = config.checkpoint_every and step % config.checkpoint_every == 0
        final = step == config.steps
        if step % config.record_every == 0 or final or periodic:
            trace.append(float(loss.detach()))
            loss_steps.append(step)
            if progress is not None:
                progress("training", model=config.seed, iteration=step, loss=trace[-1])
        if periodic or final:
            if _state_hash(model.temp1) != before:
                raise RuntimeError("frozen front state changed")
            model.history = previous + (dict(segment, steps=step, fusion_hash=_state_hash(model.temp2)),)
            if directory is not None:
                save_checkpoint(model, Path(directory) / f"fusion-{config.seed}-{step}.pt")
    model.zero_grad(set_to_none=True)
    model.history = copy.deepcopy(model.history)
    return model.eval().requires_grad_(False), trace


@torch.no_grad()
def quality(model, clean, seed):
    """Per-window PSNR before quantization under a common independent noise draw.

    'triplets' scores the three estimates against clean frames 1, 2 and 3.
    'front' is the center column of 'triplets'. The final fusion targets frame 2.
    """
    if not isinstance(model, FusionModel) or any(m.training for m in model.modules()):
        raise ValueError("quality requires a frozen evaluation model")
    gen = torch.Generator(device=clean.device).manual_seed(_seed(seed))
    noisy = (clean + torch.randn(clean.shape, device=clean.device, generator=gen) * 25 / 255).clamp(0, 1)
    middle, noise = model._triplets(noisy)
    h, w = clean.shape[-2:]
    fused = model.temp2(*middle, noise)[..., :h, :w]
    front = torch.stack([x[..., :h, :w] for x in middle], dim=1)

    def psnr(pred, target):
        return -10 * torch.log10(((pred.clamp(0, 1) - target) ** 2).mean((-3, -2, -1)))

    values = psnr(front, clean[:, 1:4])
    return dict(input=psnr(noisy[:, 2], clean[:, 2]).tolist(), front=values[:, 1].tolist(),
                triplets=values.tolist(), fusion=psnr(fused, clean[:, 2]).tolist())
