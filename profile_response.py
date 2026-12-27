"""Registration with response projection for independent temporal fusion controls.

All inputs to the deployed service are quantized RGB. Only registration uses
differentiable models. No gradients are taken through the service or the codec.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

RGB = (.299, .587, .114)
RCOND = 1e-6
MIN_NORM = 1e-8


def _validate(x):
    if x.ndim != 5 or x.shape[1:3] != (5, 3) or not len(x):
        raise ValueError("expected [N,5,3,H,W]")
    h, w = x.shape[-2:]
    if h % 8 or w % 8 or (h*w // 64) % 2:
        raise ValueError("use an even number of whole 8x8 tiles")
    if not x.is_floating_point() or not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("expected finite floating-point RGB in [0,1]")


def sensor(z):
    """Luminance block averages in the input tensor's range."""
    if z.ndim != 4 or z.shape[1] != 3 or any(d % 8 for d in z.shape[-2:]):
        raise ValueError("expected NCHW RGB with whole 8x8 blocks")
    return F.avg_pool2d((z*z.new_tensor(RGB)[None,:,None,None]).sum(1,keepdim=True),8).flatten(1)


def fit_basis(owner, control):
    """Independent least squares per pair. No centering over spatial positions."""
    a, r = np.asarray(owner, np.float64), np.asarray(control, np.float64)
    if a.ndim != 2 or not a.size or r.ndim != 3 or r.shape[:2] != a.shape or not r.shape[2]:
        raise ValueError("expected owner [N,D] and controls [N,D,K]")
    if not np.isfinite(a).all() or not np.isfinite(r).all():
        raise ValueError("nonfinite template")
    u = np.linalg.pinv(r, rcond=RCOND) @ a[...,None]
    return (a[...,None] - r @ u)[...,0], u[...,0]


def _field(net, x, delta):
    yp, ym = net(torch.cat((x + delta, x - delta))/255.).chunk(2)
    return sensor(yp - ym)


def _envelope(x, delta, networks):
    """Coefficients computed without a graph. Replay one VJP at a time."""
    with torch.no_grad():
        obs = torch.stack([_field(m,x,delta) for m in networks], -1).cpu().numpy()
        residual, coefficient = fit_basis(obs[:,:,0], obs[:,:,1:])
        direction = torch.as_tensor(residual,device=x.device,dtype=x.dtype)
        factors = torch.as_tensor(np.column_stack((np.ones(len(x)),-coefficient)),device=x.device,dtype=x.dtype)
    grad = torch.zeros_like(x)
    for j,m in enumerate(networks):
        value = (_field(m,x,delta)*direction*factors[:,j,None]).sum()
        if value.requires_grad:
            grad += torch.autograd.grad(value, delta)[0]
    return grad, np.square(residual).sum(1)


def make_profile(clean, owner, controls, seed, amplitude=20, nsteps=6, mode="profile"):
    """One carrier step then ascent of projected power or its mean-subtraction control."""
    _validate(clean)
    controls = tuple(controls)
    if not controls or any(m.training for m in (owner,*controls)):
        raise ValueError("use a frozen owner and a nonempty frozen control set")
    if not isinstance(amplitude,int) or not 0 < amplitude < 128 or not isinstance(nsteps,int) or nsteps < 1:
        raise ValueError("invalid amplitude or step count")
    if mode not in ("profile","subtract","carrier"):
        raise ValueError("unknown registration rule")
    gen = torch.Generator(device=clean.device).manual_seed(seed)
    inp = clean.detach()*255.
    x = (inp+25*torch.randn(inp.shape,device=clean.device,generator=gen)).round().clamp(0,255)
    # Preserve the noise and sign stream of the reference implementation.
    torch.randn(inp.shape,device=clean.device,generator=gen)
    b,t,c,h,w = x.shape
    count = h*w//64
    signs = (torch.rand(b,count,generator=gen,device=clean.device).argsort(1)<count//2).float()*2-1
    target = signs.reshape(b,1,h//8,w//8).repeat_interleave(8,-2).repeat_interleave(8,-1)
    target = target*x.new_tensor(RGB).view(1,3,1,1)
    limit = torch.minimum(x,255-x).clamp_max(amplitude)
    limit[:,:4]=0
    delta = torch.zeros_like(x)
    power = []
    for it in range(nsteps):
        delta.requires_grad_()
        if it and mode == "profile":
            grad, energy = _envelope(x,delta,(owner,*controls))
            power.append(energy.tolist())
        else:
            yp,ym = owner(torch.cat((x+delta,x-delta))/255).chunk(2)
            grad, = torch.autograd.grad(((yp-ym)*target).sum(),delta)
            if mode == "subtract":
                for m in controls:
                    yp,ym = m(torch.cat((x+delta,x-delta))/255).chunk(2)
                    grad -= torch.autograd.grad(((yp-ym)*target).sum(),delta)[0]/len(controls)
        if not torch.isfinite(grad).all():
            raise FloatingPointError("invalid registration derivative")
        delta = (delta+5*grad.sign()).clamp(-limit,limit).detach()
    pairs = torch.stack((x+delta,x-delta),1).flatten(0,1)/255.
    if not torch.equal(pairs[::2,:4],pairs[1::2,:4]) or delta.abs().max()>amplitude:
        raise ArithmeticError("prefix or amplitude violation")
    return pairs, target, power


def tile_differences(v):
    x=np.asarray(v)
    if x.ndim!=4 or x.shape[-1]!=3 or x.dtype!=np.uint8 or len(x)%2 or not x.size:
        raise ValueError("expected paired uint8 NHWC centers")
    _,h,w,_=x.shape
    if h%8 or w%8:
        raise ValueError("partial tiles")
    y=np.einsum('nhwc,c->nhw', x[::2].astype(np.float64)-x[1::2], np.array(RGB))
    return y.reshape(len(y),h//8,8,w//8,8).mean((2,4)).reshape(len(y),-1)


class Registration:
    """A raw owner/control bank, measured on integer centers after optimization."""
    def __init__(self,owner,control):
        self.a=tile_differences(owner)
        self.shape=owner.shape
        if not len(control) or any(v.shape!=self.shape for v in control):
            raise ValueError("controls must share the owner's registration")
        self.r=np.stack([tile_differences(v) for v in control],-1)
        self.w,self.coeff=fit_basis(self.a,self.r)
        self.w2=(self.w**2).sum(1)
        self.w[self.w2<MIN_NORM]=0.
        self.w2[self.w2<MIN_NORM]=0.

    def record(self):
        return dict(w2=self.w2.tolist(),a2=(self.a**2).sum(1).tolist(),coeff=self.coeff.tolist(),
                    gram=(self.r.transpose(0,2,1)@self.r).tolist(),
                    sv=np.linalg.svd(self.r,compute_uv=False).tolist())

    def moments(self, candidate):
        if candidate.shape!=self.shape:
            raise ValueError("query alignment mismatch")
        y=tile_differences(candidate)
        return dict(wy=(self.w*y).sum(1).tolist(),ay=(self.a*y).sum(1).tolist(),y2=(y*y).sum(1).tolist())


def readout(reg,row):
    """Project each pair separately, pool once. Zero energy returns a neutral 0."""
    w2,a2,wy,ay,y2=[np.asarray(z,np.float64) for z in (reg["w2"],reg["a2"],row["wy"],row["ay"],row["y2"])]
    if any(x.ndim!=1 or x.shape!=w2.shape or not x.size or not np.isfinite(x).all() for x in (w2,a2,wy,ay,y2)):
        raise ValueError("invalid per-pair moments")
    if np.any(w2<0) or np.any(y2<0) or np.any(w2>a2+1e-7*np.maximum(1,a2)):
        raise ValueError("invalid energies")
    def ratio(u,v):
        return float(u/v) if v>0 else 0.
    return dict(gain=ratio(wy.sum(),w2.sum()),direction=ratio(wy.sum(),np.sqrt(w2.sum()*y2.sum())),
                tile=ratio(ay.sum(),np.sqrt(a2.sum()*y2.sum())),observable=bool(y2.sum()>0 and w2.sum()>0))
