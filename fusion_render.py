"""Render frozen fusion models while sharing verified, identical front estimates.

Bank(models, front_labels).render(q) returns one uint8 RGB array per model.
Keep models read-only for the bank's lifetime. Rebuild after changing weights,
buffers, architecture, device, dtype or evaluation mode. Normal in-place state
changes and replacement modules are detected. Do not write through .data or
external aliases. validate() also repeats the full front-byte check.

Only front identity metadata survives a call. Each query, each label and each
16-window chunk gets its own triplet estimates. There is no query cache.
"""

import hashlib
from collections.abc import Mapping

import torch

if __package__:
    from .fusion_family import FusionModel
else:
    from fusion_family import FusionModel


def _state(module):
    # Include nonpersistent buffers. Running moments are part of the operator.
    yield from module.named_parameters(remove_duplicate=False)
    yield from module.named_buffers(remove_duplicate=False)


def _architecture(front):
    """Describe the operator tree and public non-tensor settings, e.g. BN eps."""
    result = []
    for name, layer in front.named_modules(remove_duplicate=False):
        settings = tuple(sorted(
            (k, repr(v)) for k, v in vars(layer).items()
            if not k.startswith("_") and isinstance(v, (bool, int, float, str, tuple, list, type(None)))
        ))
        result.append((name, type(layer), layer.extra_repr(), settings))
    return tuple(result)


def _front_identity(front):
    layout, payload = [], []
    for name, t in _state(front):
        layout.append((name, tuple(t.shape), tuple(t.stride()), t.dtype, t.device))
        payload.append(t.detach().contiguous().reshape(-1).view(torch.uint8))
    # One host transfer per model at construction, independent of layer count.
    h = hashlib.sha256()
    if payload:
        h.update(torch.cat(payload).cpu().numpy().tobytes())
    return _architecture(front), tuple(layout), h.hexdigest()


def _guard(model):
    """Cheap mutation checks. No per-layer device-to-host copies."""
    modules = []
    for m in model.modules():
        if m.training:
            raise ValueError("all stages and BN layers must be in evaluation mode")
        if m._forward_hooks or m._forward_pre_hooks or "forward" in vars(m):
            raise ValueError("custom forward hooks or instance overrides are unsupported")
        if isinstance(m, torch.nn.BatchNorm2d) and not m.track_running_stats:
            raise ValueError("evaluation requires fixed BN statistics")
        modules.append(id(m))
    tensors = []
    for name, t in _state(model):
        if t.requires_grad or t.is_meta or t.layout != torch.strided or t.is_inference():
            raise ValueError("expected frozen, materialized, versioned model state")
        tensors.append((name, id(t), t.data_ptr(), t._version, t.device, t.dtype, tuple(t.stride())))
    return tuple(modules), tuple(tensors), _architecture(model.temp1)


class Bank:
    """Group ordinary FusionModel instances by a caller-supplied front label.

    Labels select potential reuse only. A mismatch in front classes, settings,
    parameters, buffers or tensor layouts rejects the group. Distinct labels
    are always rendered independently. Instances are borrowed, never modified.
    """

    def __init__(self, models, front_labels):
        if not isinstance(models, Mapping) or not models or not isinstance(front_labels, Mapping):
            raise ValueError("expected nonempty model and front-label mappings")
        if models.keys() != front_labels.keys():
            raise ValueError("front_labels must cover exactly the model keys")
        self._models = dict(models)
        self._groups = {}
        self._identities = {}
        self._guards = {}
        devices = set()
        for key, model in self._models.items():
            if type(model) is not FusionModel:
                raise TypeError("Bank expects unwrapped FusionModel instances")
            label = front_labels[key]
            if label is None:
                raise ValueError("a front label cannot be None")
            self._guards[key] = _guard(model)
            devices.update(t.device for _, t in _state(model))
            if len(devices) > 1:
                raise ValueError("all models must be on one device")
            identity = _front_identity(model.temp1)
            if self._identities.setdefault(label, identity) != identity:
                raise ValueError(f"different front operators assigned to label {label!r}")
            self._groups.setdefault(label, []).append(key)
        self._device = next(iter(devices), None)

    def _check(self):
        for key, model in self._models.items():
            if self._guards[key] != _guard(model):
                raise RuntimeError(f"state changed for {key!r}. Rebuild the bank")

    def validate(self):
        """Explicitly recheck all front tensors and module settings."""
        self._check()
        for label, keys in self._groups.items():
            for key in keys:
                if _front_identity(self._models[key].temp1) != self._identities[label]:
                    raise RuntimeError(f"front changed for {key!r}. Rebuild the bank")

    @torch.inference_mode(False)
    @torch.no_grad()
    def render(self, q):
        """Map float [N,5,3,H,W] to ordered CPU uint8 [N,5,H,W,3] arrays.

        Time-major ordering, replicated boundaries, chunk size and rounding
        follow the single-model renderer. Padded estimates are consumed before
        cropping, with each of the three front calls kept separate.
        """
        if not isinstance(q, torch.Tensor) or q.ndim != 5 or tuple(q.shape[1:3]) != (5, 3):
            raise ValueError("expected a [N,5,3,H,W] tensor")
        if not q.is_floating_point() or min(q.shape) < 1:
            raise ValueError("expected nonempty floating-point queries")
        if self._device is not None and q.device != self._device:
            raise ValueError("queries and all model state must be on one device")
        self._check()
        n, _, _, h, w = q.shape
        padded = q[:, [0, 0, 0, 1, 2, 3, 4, 4, 4]]
        windows = torch.cat([padded[:, i:i + 5] for i in range(5)])
        result = {}
        for keys in self._groups.values():
            representative = self._models[keys[0]]
            pending = {key: [] for key in keys}
            for chunk in windows.split(16):
                triplets, sigma = representative._triplets(chunk)
                shared = (*triplets, sigma)
                versions = tuple(t._version for t in shared)
                for key in keys:
                    y = self._models[key].temp2(*shared)[..., :h, :w]
                    if versions != tuple(t._version for t in shared):
                        raise RuntimeError("fusion modified shared estimates or noise map")
                    pending[key].append(y)
                del triplets, sigma, shared
            for key in keys:
                y = torch.cat(pending.pop(key)).clamp(0, 1)
                grid = (255 * y).round().byte().reshape(5, n, 3, h, w)
                result[key] = grid.permute(1, 0, 3, 4, 2).contiguous().cpu().numpy()
        self._check()
        return {key: result[key] for key in self._models}


def render_bank(models, q, front_labels):
    """Validate and render once. Keep a Bank for repeated query batches."""
    return Bank(models, front_labels).render(q)
