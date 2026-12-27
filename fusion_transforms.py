"""Post-training changes to the fusion stage of a two-stage video denoiser.

prune(model, .10) and quantize(model, 8) return (independent_model, report).
Call each on the same original model to compare interventions separately.
Only ordinary Conv2d weights under temp2 are eligible. Quantization stores
dequantized weights in the original floating dtype. No activation changes,
integer kernels, sparse acceleration or storage savings are implied.

The reports are JSON-compatible. SHA-256 covers the tensor names, shapes,
dtypes and contiguous CPU bytes in sorted order. Front and fusion digests use
names relative to each stage, matching fusion_family. Training history on the
copy describes the unmodified ancestor. Retain the transform report with it.
"""

import copy
import hashlib
import math

import torch
from torch import nn


_BN = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)


def _bytes(tensor):
    """Read canonical contiguous bytes without depending on a NumPy bridge."""
    data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    for chunk in data.split(131072):
        yield bytes(chunk.tolist())


def _header(name, tensor):
    return repr((name, tuple(tensor.shape), str(tensor.dtype))).encode()


def _hash_tensor(name, tensor):
    h = hashlib.sha256(_header(name, tensor))
    for part in _bytes(tensor):
        h.update(part)
    return h.hexdigest()


def _storage(tensor):
    return tensor.device, tensor.untyped_storage().data_ptr()


def _inspect(model):
    if not isinstance(model, nn.Module) or any(
        not isinstance(getattr(model, name, None), nn.Module) for name in ("temp1", "temp2")
    ):
        raise TypeError("expected a model with temp1 and temp2 stages")
    if model.temp1 is model.temp2:
        raise ValueError("the front and fusion must not share a stage")
    bn_names, kernels = set(), {}
    for name, module in model.named_modules(remove_duplicate=False):
        if isinstance(module, _BN):
            bn_names.update(name + "." + key for key in module.state_dict())
        if (name == "temp2" or name.startswith("temp2.")) and isinstance(module, nn.Conv2d):
            if not isinstance(module.weight, nn.Parameter) or module._parameters.get("weight") is not module.weight:
                raise ValueError("expected ordinary Conv2d weights without a reparameterization")
            if not module.weight.is_floating_point() or module.weight.ndim != 4 or not module.weight.numel():
                raise ValueError("expected nonempty floating-point fusion kernels")
            kernels[name + ".weight"] = module.weight
    if not kernels:
        raise ValueError("no Conv2d kernels in temp2")
    state = model.state_dict()
    if not kernels.keys() <= state.keys():
        raise ValueError("incomplete fusion state")
    stores = {}
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided or tensor.is_meta:
            raise TypeError("expected materialized dense state tensors")
        if tensor.numel():
            key = _storage(tensor)
            if key in stores and (name in kernels or stores[key] in kernels):
                raise ValueError("a fusion kernel shares storage with another state tensor")
            stores[key] = name
    return state, kernels, bn_names, set(stores)


def _digests(state, kernels, bn_names):
    groups = ("model", "front", "fusion", "bias", "bn", "protected")
    hashes = {k: hashlib.sha256() for k in groups}
    counts = {k: [0, 0] for k in groups}
    tensor_hashes = {}
    for name, value in sorted(state.items()):
        tensor = value.detach().cpu()
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"nonfinite state in {name}")
        labels = {"model": name}
        if name.startswith("temp1."):
            labels["front"] = name[6:]
        if name.startswith("temp2."):
            labels["fusion"] = name[6:]
        if name.endswith(".bias"):
            labels["bias"] = name
        if name in bn_names:
            labels["bn"] = name
        if name not in kernels:
            labels["protected"] = name
        entry = hashlib.sha256(_header(name, tensor))
        for group, relative in labels.items():
            hashes[group].update(_header(relative, tensor))
            counts[group][0] += 1
            counts[group][1] += tensor.numel()
        for part in _bytes(tensor):
            entry.update(part)
            for group in labels:
                hashes[group].update(part)
        tensor_hashes[name] = entry.hexdigest()
    return {k: hashes[k].hexdigest() for k in groups}, counts, tensor_hashes


def _pruned(weight, percent):
    flat = weight.flatten()
    # Nearest integer count, including existing zeros. Equal magnitudes use
    # increasing logical OIHW index, independently of the storage strides.
    k = (flat.numel() * percent + 50) // 100
    magnitudes = flat.abs().double()
    selected = torch.argsort(magnitudes, stable=True)[:k]
    out = flat.clone()
    active = selected[flat[selected] != 0]
    out[active] = 0
    cutoff = float(magnitudes[selected[-1]]) if k else None
    return out.reshape_as(weight), {
        "selected": k,
        "selected_existing_zeros": k - active.numel(),
        "cutoff_abs": cutoff,
        "ties_at_cutoff": int((magnitudes == cutoff).sum()) if k else 0,
        "selected_at_cutoff": int((magnitudes[selected] == cutoff).sum()) if k else 0,
        "selected_index_sha256": _hash_tensor("selected_oi_hw", selected),
    }


def _quantized(weight, bits):
    bound = (1 << (bits - 1)) - 1
    rows = weight.double().flatten(1)
    maximum = rows.abs().amax(1, keepdim=True)
    scale = maximum / bound
    if ((maximum > 0) & (scale == 0)).any():
        raise ValueError("nonzero scale underflow")
    divisor = torch.where(maximum == 0, torch.ones_like(scale), scale)
    codes = (rows / divisor).round().clamp(-bound, bound).to(torch.int8)
    reconstructed = (codes.double() * scale).reshape_as(weight).to(weight.dtype)
    # A zero channel has scale zero and zero codes. Preserve any signed zeros.
    reconstructed = torch.where(weight == 0, weight, reconstructed)
    return reconstructed, {
        "code_min": int(codes.min()),
        "code_max": int(codes.max()),
        "zero_channels": int((maximum == 0).sum()),
        "scales": scale.flatten().tolist(),
        "codes_sha256": _hash_tensor("signed_codes", codes.reshape_as(weight)),
    }


def _statistics(old, new):
    errors = new.double() - old.double()
    before, after = int((old == 0).sum()), int((new == 0).sum())
    return {
        "shape": list(old.shape),
        "dtype": str(old.dtype),
        "elements": old.numel(),
        "changed": int((old != new).sum()),
        "zero_before": before,
        "zero_after": after,
        "new_zeros": int(((old != 0) & (new == 0)).sum()),
        "max_abs_error": float(errors.abs().max()),
        "squared_error": float(errors.square().sum()),
        "original_energy": float(old.double().square().sum()),
    }


@torch.no_grad()
def _transform(model, method, value):
    state, kernels, bn, stores = _inspect(model)
    before, counts, original = _digests(state, kernels, bn)
    result = copy.deepcopy(model)
    new_state, new_kernels, new_bn, new_stores = _inspect(result)
    if result is model or stores & new_stores:
        raise RuntimeError("the copy shares tensor storage with the source")
    if new_kernels.keys() != kernels.keys() or new_bn != bn or new_state.keys() != state.keys():
        raise RuntimeError("state structure changed during copying")
    result.eval().requires_grad_(False)
    result.zero_grad(set_to_none=True)
    layers = {}
    for name, parameter in sorted(kernels.items()):
        old = parameter.detach().cpu().contiguous()
        new, info = _pruned(old, value) if method == "prune" else _quantized(old, value)
        new_kernels[name].copy_(new.to(parameter.device))
        applied = new_kernels[name].detach().cpu()
        if not torch.equal(new, applied):
            raise RuntimeError(f"transformed kernel was not retained in {name}")
        layers[name] = {**_statistics(old, applied), **info}
    after, final_counts, transformed = _digests(result.state_dict(), new_kernels, new_bn)
    if final_counts != counts or any(module.training for module in result.modules()):
        raise RuntimeError("invalid output structure or evaluation mode")
    for name in original:
        if name in kernels:
            layers[name].update(sha256_before=original[name], sha256_after=transformed[name])
        elif original[name] != transformed[name]:
            raise RuntimeError(f"protected state changed in {name}")
    if _digests(model.state_dict(), kernels, bn)[0] != before:
        raise RuntimeError("input model state changed")
    totals = {k: sum(entry[k] for entry in layers.values())
              for k in ("elements", "changed", "zero_before", "zero_after", "new_zeros")}
    total_error = math.fsum(entry["squared_error"] for entry in layers.values())
    energy = math.fsum(entry["original_energy"] for entry in layers.values())
    totals.update(
        kernel_count=len(layers),
        max_abs_error=max(entry["max_abs_error"] for entry in layers.values()),
        squared_error=total_error,
        relative_l2_error=math.sqrt(total_error / energy) if energy else 0.,
        sparsity=totals["zero_after"] / totals["elements"],
    )
    if method == "prune":
        totals["selected"] = sum(entry["selected"] for entry in layers.values())
        policy = dict(method=method, percent=value, selection="per-layer magnitude",
                      count="nearest integer, halves up, includes existing zeros",
                      tie_break="ascending flattened OIHW index")
    else:
        qmax = (1 << (value - 1)) - 1
        policy = dict(method=method, bits=value, output_channel_axis=0,
                      code_range=[-qmax, qmax], zero_point=0, scale="max_abs / qmax",
                      rounding="nearest, ties to even", work_dtype="float64",
                      inference="dequantized floating-point weights", integer_inference=False)
    groups = {
        name: dict(sha256_before=before[name], sha256_after=after[name],
                   unchanged=before[name] == after[name], tensors=counts[name][0],
                   elements=counts[name][1])
        for name in before
    }
    return result, dict(policy=policy, scope="temp2.Conv2d.weight", groups=groups,
                        source_unchanged=True, independent_storage=True, totals=totals, layers=layers)


def prune(model, amount):
    """Layerwise unstructured magnitude pruning at a fraction of 0.10 or 0.30."""
    if type(amount) not in (int, float) or amount not in (.10, .30):
        raise ValueError("amount must be 0.10 or 0.30")
    return _transform(model, "prune", 10 if amount == .10 else 30)


def quantize(model, bits):
    """Simulate symmetric per-output-channel weight precision at 8 or 4 bits.

    The model's original float operators consume the reconstructed kernels.
    This function does not produce an integer inference engine.
    """
    if type(bits) is not int or bits not in (4, 8):
        raise ValueError("bits must be 8 or 4")
    return _transform(model, "quantize", bits)
