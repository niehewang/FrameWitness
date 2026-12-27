"""Verified FastDVDnet pair and differentiable five-frame stage swaps.

Use load_pair(path) for the two original networks, then build_cross(a, b)
for an isolated copy of a.temp1 followed by b.temp2. Both stages are temporal.
FastDVDnet by Tassano, Delon and Veit (2020)
https://arxiv.org/abs/1907.01361

Obtain models.py, model.pth and model_clipped_noise.pth separately from
https://github.com/m-tassano/fastdvdnet/tree/c8fdf6182a0340e89dd18f5df25b47337cbede6f
Keep the original bytes. The adapter accepts only this revision. Use trusted
assets under the applicable upstream terms. Calling load_pair explicitly
executes the verified upstream module. To test parity for each of the four
compositions, call preflight(directory, device="cpu") or choose CUDA.
Importing this file does not read, execute or load any upstream asset.
"""

import copy
import hashlib
import io
import json
from pathlib import Path
from types import ModuleType

import torch
from torch import nn
from torch.nn import functional as F


# https://github.com/m-tassano/fastdvdnet/tree/c8fdf6182a0340e89dd18f5df25b47337cbede6f
# Pin the raw hashes independently of the sidecar, which may travel with the files.
_SHA256 = {
    "models.py": "3b38ee3892420d1bd8b0c5b9b7d09bf44931276465c66527eff7555f2fa17532",
    "model.pth": "9d9d8413c33e3d9d961d07c530237befa1197610b9d60602ff42fd77975d2a17",
    "model_clipped_noise.pth": "8118974ac7defaa5037f73caf87e0cb53efcfa49ae77d55c05ab187f59e55949",
    "fastdvdnet.py": "b7d0ad25d07d73c314f4565143306ef3a279ff80aa882302c2f14eceaeb988e2",
}
SIGMA = 25.0 / 255.0


def _verified_files(root):
    """Check every required asset before compiling code or decoding either file."""
    manifest = root / "provenance.json"
    rows = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else None
    files = {}
    for name, digest in _SHA256.items():
        path = root / name
        if name == "fastdvdnet.py" and not path.exists():
            continue  # Optional upstream sequence wrapper, unused for center-only queries.
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
        if rows is not None:
            matches = [row for row in rows if row["name"] == name]
            if (len(matches) != 1 or matches[0]["sha256"] != digest
                    or matches[0]["size"] != len(data)):
                raise ValueError(f"provenance mismatch for {name}")
        files[name] = data
    return files


def _load_network(factory, data):
    state = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    if not isinstance(state, dict) or not state or not all(isinstance(k, str) for k in state):
        raise ValueError("expected a nonempty FastDVDnet state dictionary")
    if all(k.startswith("module.") for k in state):
        state = {k[7:]: v for k, v in state.items()}
    model = factory(num_input_frames=5)
    expected = model.state_dict()
    if state.keys() != expected.keys():
        raise ValueError(f"unexpected or missing state keys {sorted(state.keys() ^ expected.keys())}")
    for k, v in state.items():
        ref = expected[k]
        if not isinstance(v, torch.Tensor) or v.shape != ref.shape or v.dtype != ref.dtype:
            raise ValueError(f"incompatible tensor for {k}")
        if v.is_floating_point() and not torch.isfinite(v).all():
            raise ValueError(f"nonfinite tensor for {k}")
    model.load_state_dict(state, strict=True)
    return model.eval()


def load_pair(directory, device="cuda"):
    """Return (ordinary AWGN, clipped AWGN), with upstream [B,15,H,W] + map API."""
    files = _verified_files(Path(directory))
    # Execute exactly the verified bytes. Avoid a second path read, stale bytecode
    # or collision with an unrelated module called models on the search path.
    upstream = ModuleType("_verified_fastdvdnet")
    exec(compile(files["models.py"], "models.py", "exec"), upstream.__dict__)
    with torch.random.fork_rng(devices=[]):
        a, b = (_load_network(upstream.FastDVDnet, files[name])
                for name in ("model.pth", "model_clipped_noise.pth"))
    return a.to(device), b.to(device)


class _FiveFrameCross(nn.Module):
    def __init__(self, front, fusion):
        super().__init__()
        self.temp1 = copy.deepcopy(front)
        self.temp2 = copy.deepcopy(fusion)

    def forward(self, clips):
        """Float [B,5,3,H,W] RGB in unit scale. Returns raw [B,3,H,W] RGB."""
        if clips.ndim != 5 or tuple(clips.shape[1:3]) != (5, 3) or not clips.shape[0]:
            raise ValueError("expected [B,5,3,H,W] RGB clips with B > 0")
        if not clips.is_floating_point():
            raise TypeError("expected floating-point RGB in unit scale")
        batch, _, _, h, w = clips.shape
        dh, dw = (-h) % 4, (-w) % 4
        if h <= dh or w <= dw:
            raise ValueError("spatial dimension too small for reflection padding")
        packed = clips.flatten(1, 2)
        if dh or dw:
            packed = F.pad(packed, (0, dw, 0, dh), mode="reflect")
        noise = packed.new_full((batch, 1, h + dh, w + dw), SIGMA)
        frames = packed.split(3, dim=1)
        middle = [self.temp1(*frames[i:i+3], noise) for i in range(3)]
        # Do not clip the triplet estimates or final RGB. Apply service-specific
        # clipping and quantization explicitly outside the differentiable network.
        return self.temp2(*middle, noise)[..., :h, :w]


def build_cross(front, fusion):
    """Accept two originals or their stages, copy the selected modules in eval mode.

    Derivatives flow to the input and copied parameters. Original modules stay isolated.
    Choose the input noise and clipping protocol separately from stage identity.
    """
    first = getattr(front, "temp1", front)
    second = getattr(fusion, "temp2", fusion)
    if not isinstance(first, nn.Module) or not isinstance(second, nn.Module):
        raise TypeError("front and fusion must be FastDVDnet models or stage modules")
    return _FiveFrameCross(first, second).eval()


def preflight(directory, device="cuda"):
    """Check all swaps against the upstream full forward and test input gradients.

    Uses deterministic synthetic RGB. Returns a JSON-ready diagnostic and raises
    on equality of a stage's learned parameters, nonfinite outputs, parity failure
    or broken input derivatives. This diagnostic measures numerical consistency.
    """
    a, b = load_pair(directory, device)
    changed = {}
    for stage in ("temp1", "temp2"):
        left = dict(getattr(a, stage).named_parameters())
        right = dict(getattr(b, stage).named_parameters())
        changed[stage] = sum(not torch.equal(value, right[k]) for k, value in left.items())
        if not changed[stage]:
            raise ValueError(f"{stage} has identical parameters in both checkpoints")
    x = torch.rand(2, 5, 3, 17, 22, generator=torch.Generator().manual_seed(25)).to(device)
    # Reference the original 15-channel forward with a manually specified
    # 17x22 -> 20x24 reflected input, independent of the adapter's padding logic.
    packed = F.pad(x.reshape(2, 15, 17, 22), (0, 2, 0, 3), mode="reflect")
    noise = x.new_full((2, 1, 20, 24), 25 / 255)
    checks = {}
    for i, front in (("A", a), ("B", b)):
        for j, fusion in (("A", a), ("B", b)):
            ref = copy.deepcopy(front)
            ref.temp2.load_state_dict(fusion.temp2.state_dict(), strict=True)
            with torch.no_grad():
                expected = ref(packed, noise)[..., :17, :22]
            model = build_cross(front, fusion)
            with torch.enable_grad():
                query = x.detach().requires_grad_(True)
                actual = model(query)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                grad, = torch.autograd.grad(actual.square().mean(), query)
            strengths = grad.abs().amax(dim=(0, 2, 3, 4))
            if not (torch.isfinite(actual).all() and torch.isfinite(grad).all()
                    and (strengths > 0).all()):
                raise ValueError(f"nonfinite output or invalid input derivative in {i+j}")
            checks[i+j] = {
                "max_abs_error": (actual.detach() - expected).abs().max().item(),
                "gradient_max_by_frame": strengths.tolist(),
            }
    return {"changed_parameter_tensors": changed, "checks": checks}
