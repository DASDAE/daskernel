"""
PyTorch kernels for DASCore's operations.

Each is ``kernel(processor, data, **plan)`` with the keys of the plans DASCore
makes for the operation, each optional, and returns the dtype NumPy's kernel
would: torch's promotion differs, so dtypes are worked out with NumPy's
rules. None branches on the data, so each traces with `make_fx`.
"""

from __future__ import annotations

import operator

import numpy as np
import torch
from dascore.extensions import register_kernel
from torch.nn import functional


def _numpy(dtype) -> np.dtype:
    """Return NumPy's dtype of a torch dtype."""
    return np.dtype(str(dtype).removeprefix("torch."))


def _torch(dtype) -> torch.dtype:
    """Return torch's dtype of a NumPy dtype."""
    return getattr(torch, np.dtype(dtype).name)


def _tensor(value, device) -> torch.Tensor:
    """Return a plan's array as a tensor on a device; NumPy's are copied."""
    if not isinstance(value, torch.Tensor):
        # Torch takes no negative strides.
        value = torch.tensor(np.asarray(value, order="C"))
    return value.to(device)


def _along(vector, axis: int, ndim: int):
    """Return a vector shaped to broadcast along one axis of an array."""
    shape = [1] * ndim
    shape[axis] = -1
    return vector.reshape(shape)


def _with(data, value, op):
    """Return ``op(data, value)`` in NumPy's dtype: a NumPy scalar's counts."""
    dtype = np.result_type(_numpy(data.dtype), value)
    return op(data.to(_torch(dtype)), value)


def _as_float(data):
    """Return data which cannot hold a fraction as float64, as NumPy promotes."""
    inexact = data.is_floating_point() or data.is_complex()
    return data if inexact else data.to(torch.float64)


# --- Complex parts


@register_kernel("abs", "pytorch")
def _abs(processor, data):
    """Return the magnitude of every sample; booleans are their own."""
    return data if data.dtype == torch.bool else data.abs()


@register_kernel("real", "pytorch")
def _real(processor, data):
    """Return the real part; real data come back as they are, a no-op."""
    return data.real if data.is_complex() else data


@register_kernel("imag", "pytorch")
def _imag(processor, data):
    """Return the imaginary part, which is zeros of their own dtype for real data."""
    return data.imag if data.is_complex() else torch.zeros_like(data)


@register_kernel("conj", "pytorch")
def _conj(processor, data):
    """Return the conjugate; real data come back as they are, a no-op."""
    # Not torch's lazy conjugate, which NumPy cannot read.
    return data.conj_physical() if data.is_complex() else data


@register_kernel("angle", "pytorch")
def _angle(processor, data):
    """Return the phase angle, in the dtype NumPy's angle gives."""
    if data.is_complex():
        return data.angle()
    # Not one rule: bool gives float64 and int8 float16, as NumPy promotes.
    real = data.to(_torch(np.angle(np.empty(0, _numpy(data.dtype))).dtype))
    return torch.atan2(torch.zeros_like(real), real)


# --- Trends and tapers


@register_kernel("detrend", "pytorch")
def _detrend(processor, data, *, axis=None):
    """
    Return the data less a constant or linear trend, fit to their non-NaN samples.

    As DASCore's NumPy kernel: where any sample is NaN, a trace too short for
    the fit comes back NaN; where none is, scipy's fit of one sample is flat,
    and scipy subtracts a constant trend in the data's dtype.
    """
    out = np.dtype(processor.get_dtype(_numpy(data.dtype)))
    dtype = _torch(out)
    values = data.to(_torch(np.result_type(out, np.float64)))
    valid = ~values.isnan()
    y = torch.where(valid, values, 0)
    count = valid.sum(axis, keepdim=True)
    trend = y.sum(axis, keepdim=True) / count
    if processor.type == "constant":
        kept = data.to(dtype) - trend.to(dtype)
        # With NaN, DASCore's own fit subtracts in double.
        return torch.where(valid.all(), kept, (values - trend).to(dtype))
    x = torch.arange(data.shape[axis], dtype=torch.float64, device=data.device)
    x = _along(x, axis, data.ndim)
    x_mean = (x * valid).sum(axis, keepdim=True) / count
    dx = torch.where(valid, x - x_mean, 0)
    spread = (dx * dx).sum(axis, keepdim=True)
    slope = (dx * y).sum(axis, keepdim=True) / spread
    flat = (spread == 0) & valid.all()
    trend = trend + torch.where(flat, 0, slope) * (x - x_mean)
    return (values - trend).to(dtype)


@register_kernel("taper", "pytorch")
def _taper(processor, data, *, axis=None, start=None, stop=None, head=None, tail=None):
    """Return the data, as floats, with their ends scaled by the ramps."""
    data = _as_float(data)
    envelope = torch.ones(data.shape[axis], dtype=torch.float64, device=data.device)
    if head is not None:
        envelope[:start] = _tensor(head, data.device).ravel()
    if tail is not None:
        envelope[stop:] = _tensor(tail, data.device).ravel()
    # Scaled in double, as the ramps are, then kept in the data's precision.
    return (data * _along(envelope, axis, data.ndim)).to(data.dtype)


# --- Fourier transforms


def _fft_input(data, complex_input: bool):
    """Return data in the dtype NumPy's FFT takes them in: half as single."""
    if data.is_complex():
        return data
    if data.is_floating_point() and data.dtype.itemsize <= 4:
        dtype = torch.complex64 if complex_input else torch.float32
    elif complex_input:
        dtype = torch.complex128
    elif data.is_floating_point():
        return data
    else:
        dtype = torch.float64
    return data.to(dtype)


@register_kernel("dft", "pytorch")
def _dft(
    processor,
    data,
    *,
    axes=None,
    db=None,
    divisor=None,
    pad_width=None,
    real=None,
    scale=None,
    square=None,
    step=None,
):
    """Return the scaled, centred transform, or a spectrum made from it."""
    if not axes:
        return data
    if real and data.is_complex():
        # The error scipy's real transform, which NumPy data take, raises.
        raise TypeError("x must be a real sequence")
    if pad_width is not None:
        data = functional.pad(data, [x for pair in pad_width[::-1] for x in pair])
    transform = torch.fft.rfftn if real else torch.fft.fftn
    data = _with(transform(_fft_input(data, not real), dim=axes), step, operator.mul)
    # The one-sided axis of a real transform is not centred.
    if shifted := (axes[:-1] if real else axes):
        data = torch.fft.fftshift(data, dim=shifted)
    if divisor is None:
        return data
    amplitude = data.abs()
    if scale is not None:
        amplitude = _with(amplitude, scale, operator.mul)
    out = amplitude * amplitude if square else amplitude
    out = _with(out, divisor, operator.truediv)
    if db is None:
        return out
    # No higher a floor than double's, whatever the precision.
    floor = min(torch.finfo(out.dtype).eps, np.finfo(np.float64).eps)
    return _with(torch.log10(out + floor), db, operator.mul)


@register_kernel("idft", "pytorch")
def _idft(
    processor, data, *, axes=None, indexer=None, real=None, sizes=None, step=None
):
    """Return the unscaled, uncentred inverse transform, trimmed of padding."""
    data = _with(data, step, operator.truediv)
    if axes:
        if shifted := (axes[:-1] if real else axes):
            data = torch.fft.ifftshift(data, dim=shifted)
        inverse = torch.fft.irfftn if real else torch.fft.ifftn
        data = inverse(_fft_input(data, True), s=sizes, dim=axes)
    return data if indexer is None else data[indexer]
