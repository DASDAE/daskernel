"""
PyTorch kernels for DASCore's window and notch filters; see `_kernels`.

The median and Hampel filters have none, as on JAX.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import torch
from dascore.extensions import register_kernel
from scipy.signal import savgol_coeffs
from torch.nn import functional

from daskernel.pytorch._kernels import (
    _numpy,
    _refuse,
    _refuse_short,
    _rows,
    _tensor,
    _torch,
    _zero_phase,
)

# ndimage's boundary modes, as np.pad's.
_PADS = {
    "reflect": "symmetric",
    "grid-mirror": "symmetric",
    "mirror": "reflect",
    "nearest": "edge",
    "wrap": "wrap",
    "grid-wrap": "wrap",
    "constant": "constant",
    "grid-constant": "constant",
}


def _correlate(x, weights, mode, cval, origin: int = 0):
    """
    Return ndimage's `correlate1d` of float64 data along their last axis,
    summed in its order, so results it truncates to integers agree.
    """
    if mode not in _PADS:
        raise RuntimeError("boundary mode not supported")
    size, half, n = len(weights), len(weights) // 2, x.shape[-1]
    pad = (half + origin, size - half - 1 - origin)
    if _PADS[mode] == "constant":
        padded = functional.pad(x, pad, value=cval)
    else:
        # The samples each padded one reads, as np.pad picks them.
        index = np.pad(np.arange(n), pad, mode=_PADS[mode])
        padded = x[..., _tensor(index, x.device)]
    taps = [padded[..., k : k + n] for k in range(size)]
    eps = np.finfo(np.float64).eps
    for sign in (1, -1):
        mirrored = weights[:half] - sign * weights[::-1][:half]
        if size % 2 and np.all(np.abs(mirrored) <= eps):
            # Symmetric or antisymmetric: pairs folded, the farthest first.
            out = taps[half] * weights[half]
            for k in range(half):
                out = out + (taps[k] + sign * taps[-1 - k]) * weights[k]
            return out
    return sum(tap * weight for tap, weight in zip(taps, weights, strict=True))


def _ndimage(data, passes, cval):
    """
    Return ndimage's 1-D correlations, ``(axis, weights, mode)``, run in turn,
    each stored in the data's dtype as C casts: integers truncated and
    wrapped, booleans as their byte.
    """
    dtype = _numpy(data.dtype)
    if dtype.kind == "c":
        # Each part on its own, as scipy filters complex data.
        real = _ndimage(data.real, passes, np.real(cval))
        return torch.complex(real, _ndimage(data.imag, passes, np.imag(cval)))
    if dtype == np.float16:
        raise RuntimeError(f"array type {dtype!r} not supported")
    for axis, weights, mode in passes:
        x = data.movedim(axis, -1).to(torch.float64)
        out = _correlate(x, weights, mode, float(cval))
        if dtype.kind in "biu":
            out = out.to(torch.int64)
        # Booleans' bytes held in int64: inductor's CPU code overflows
        # casting bytes to booleans.
        out = out & 255 if dtype.kind == "b" else out.to(data.dtype)
        data = out.movedim(-1, axis)
    return data.to(_torch(dtype))


@register_kernel("gaussian_filter", "pytorch")
def _gaussian_filter(processor, data, *, axes=None, size=None):
    """Return the data smoothed along the axes, as scipy's `gaussian_filter`."""
    mode = processor.mode
    modes = [mode] * len(axes) if isinstance(mode, str) else list(mode)
    passes = []
    for axis, mode in zip(axes, modes, strict=True):
        sigma = float(size[axis])
        if sigma > 1e-15:
            radius = int(processor.truncate * sigma + 0.5)
            x = np.arange(-radius, radius + 1)
            phi = np.exp(-0.5 / (sigma * sigma) * x**2)
            passes.append((axis, (phi / phi.sum())[::-1], mode))
    return _ndimage(data, passes, processor.cval)


_DIFFERENCE, _SMOOTH = np.array([-1.0, 0.0, 1.0]), np.array([1.0, 2.0, 1.0])


@register_kernel("sobel_filter", "pytorch")
def _sobel_filter(processor, data, *, axis=None):
    """Return the Sobel gradient along the axis, smoothed along the others."""
    mode = processor.mode
    others = [(x, _SMOOTH, mode) for x in range(data.ndim) if x != axis]
    return _ndimage(data, [(axis, _DIFFERENCE, mode), *others], processor.cval)


def _savgol(x, length: int, order: int, mode: str, cval):
    """Return scipy's `savgol_filter` of float64 data along their last axis."""
    weights = savgol_coeffs(length, order)[::-1]
    # As `convolve1d`, an even window one sample later.
    origin = -1 + length % 2
    if mode != "interp":
        return _correlate(x, weights, mode, cval, origin)
    n = x.shape[-1]
    if length > n:
        msg = (
            "If mode is 'interp', window_length must be less than or equal to "
            "the size of x."
        )
        raise ValueError(msg)
    out = _correlate(x, weights, "constant", 0.0, origin)
    # The ends: polynomials fit to the first and last windows.
    half = length // 2
    first, last = x[..., :length], x[..., -length:]
    edges = torch.cat([first, last], -1)
    _refuse(~edges.isfinite(), "array must not contain infs or NaNs")
    # The fit's hat matrix, from an orthonormal basis of scaled powers.
    basis, _ = np.linalg.qr(np.vander(np.linspace(-1, 1, length), order + 1))
    hat = _tensor(basis @ basis.T, x.device)
    head, tail = first @ hat[:half].T, last @ hat[length - half :].T
    return torch.cat([head, out[..., half : n - half], tail], -1)


_SAVGOL_MODES = ("mirror", "constant", "nearest", "interp", "wrap")


@register_kernel("savgol_filter", "pytorch")
def _savgol_filter(processor, data, *, axes=None, size=None):
    """Return the data filtered along each axis in turn, as scipy's `savgol_filter`."""
    mode = processor.mode
    if mode not in _SAVGOL_MODES:
        msg = "mode must be 'mirror', 'constant', 'nearest' 'wrap' or 'interp'."
        raise ValueError(msg)
    dtype = _torch(processor.get_dtype(_numpy(data.dtype)))
    # scipy keeps single data single between axes, and makes others double;
    # complex data lose their imaginary part.
    work = torch.float32 if data.dtype == torch.float32 else torch.float64
    data = (data.real if data.is_complex() else data).to(work)
    for axis in axes:
        x = data.movedim(axis, -1).to(torch.float64)
        out = _savgol(x, size[axis], processor.polyorder, mode, processor.cval)
        data = out.to(work).movedim(-1, axis)
    return data.to(dtype)


def _less(a, b):
    """Return ``a < b``, complex ordered by real part then imaginary, as NumPy's."""
    if not a.is_complex():
        return a < b
    b = torch.as_tensor(b, dtype=a.dtype, device=a.device)
    return (a.real < b.real) | ((a.real == b.real) & (a.imag < b.imag))


@register_kernel("wiener_filter", "pytorch")
def _wiener_filter(processor, data, *, axes=None, size=None):
    """Return the data Wiener filtered by the window's mean and variance, as scipy's."""
    dtype = _torch(processor.get_dtype(_numpy(data.dtype)))
    work = _torch(np.result_type(_numpy(data.dtype), np.float64))

    def mean(x):
        """Return the mean of each window, zero padded, as scipy's `correlate`."""
        x = x.to(work)
        for axis, width in enumerate(size):
            pad = [0, 0] * (x.ndim - 1 - axis) + [width // 2, (width - 1) // 2]
            x = functional.pad(x, pad).unfold(axis, width, 1).sum(-1)
        return x / math.prod(size)

    local = mean(data)
    # Squared in the data's dtype, as NumPy does.
    variance = mean(data * data) - local * local
    noise = processor.noise
    if noise is None:
        noise = variance.mean()
    elif np.ndim(noise):
        # Per-channel estimates, as NumPy broadcasts them.
        noise = _tensor(noise, data.device)
    out = (data.to(work) - local) * (1 - noise / variance) + local
    return torch.where(_less(variance, noise), local, out).to(dtype)


@register_kernel("notch_filter", "pytorch")
def _notch_filter(processor, data, *, filters=None):
    """Return the data with each notch run forward and back, as scipy's `filtfilt`."""
    dtype = _torch(processor.get_dtype(_numpy(data.dtype)))
    for axis, b, a in filters:
        # One section, normalized as iirnotch makes it.
        sos = torch.cat([_tensor(b, data.device), _tensor(a, data.device)])[None]
        edge = 3 * max(len(b), len(a))
        _refuse_short(data.shape[axis], edge)
        filtered = functools.partial(_zero_phase, sos, width=edge, edge=edge)
        data = _rows(data, axis, filtered)
    return data.to(dtype)
