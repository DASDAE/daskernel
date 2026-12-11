"""PyTorch kernels for DASCore's spectral and domain operations; see `_kernels`."""

from __future__ import annotations

import operator

import numpy as np
import torch
from dascore.extensions import register_kernel
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from daskernel.pytorch._kernels import (
    _as_float,
    _dft,
    _fft_input,
    _idft,
    _numpy,
    _real,
    _tensor,
    _torch,
    _with,
)
from daskernel.pytorch._signal import _analytic

# Eagerly, the most samples a chunk's temporaries hold.
_CHUNK = 2**20


def _mapped(fn, values, size: int):
    """
    Return `fn` of `values` in chunks, joined: eagerly, of at most `_CHUNK`
    samples at `size` a value; traced, one, which inductor fuses.
    """
    count = len(values) if get_proxy_mode() else _CHUNK // max(size, 1)
    return torch.cat([fn(x) for x in torch.split(values, max(count, 1))])


@register_kernel("correlate_shift", "pytorch")
def _correlate_shift(processor, data, *, axis=None, step=None):
    """Return the data rolled so zero lag is central, over the step if given."""
    data = torch.roll(data, data.shape[axis] // 2, axis)
    return data if step is None else _with(_as_float(data), step, operator.truediv)


def _wrapped_mean(data, size: int, axis: int):
    """Return ndimage's `uniform_filter1d`, ends wrapped, summed in double."""
    n = data.shape[axis]
    index = _tensor((np.arange(n + size - 1) - size // 2) % n, data.device)
    windows = data.to(torch.float64).index_select(axis, index).unfold(axis, size, 1)
    return (windows.sum(-1) / size).to(data.dtype)


@register_kernel("whiten", "pytorch")
def _whiten(
    processor,
    data,
    *,
    axis=None,
    dft=None,
    env=None,
    idft=None,
    transform=None,
    window=None,
):
    """Return the data with flattened, or smoothed, amplitudes and their phases."""
    if transform:
        data = _dft(processor, data, **dft)
    # Zero's phase is zero, as NumPy's FFT leaves it; torch's may be -0.0, or pi.
    out = torch.where(data == 0, 1, torch.exp(1j * data.angle()))
    if window is not None:
        amp = data.abs()
        smooth = _wrapped_mean(amp, window, axis)
        if (level := processor.water_level) is not None:
            floor = _with(smooth.amax(), level, operator.mul).to(smooth.dtype)
            smooth = torch.where(smooth < floor, floor, smooth)
        out = amp / smooth * out
    if env is not None:
        out = out * _tensor(env, out.device)
    return _idft(processor, out, **idft) if transform else out


@register_kernel("slope_filter", "pytorch")
def _slope_filter(processor, data, *, dft=None, idft=None, mask=None, transform=None):
    """Return the data masked in the 2D Fourier domain."""
    if transform:
        data = _dft(processor, data, **dft)
    data = data * _tensor(mask, data.device)
    return _real(processor, _idft(processor, data, **idft)) if transform else data


@register_kernel("phase_weighted_stack", "pytorch")
def _phase_weighted_stack(
    processor, data, *, squeeze=None, stack_axis=None, transform_axis=None
):
    """Return the mean along the stack axis, weighted by its phases' coherence."""
    real = processor.get_dtype(_numpy(data.dtype))
    analytic = _analytic(data, transform_axis, np.result_type(real, np.complex64))
    unit = analytic / analytic.abs().clamp_min(np.finfo(real).eps)
    coherence = unit.mean(stack_axis, keepdim=True).abs()
    mean = _as_float(data).mean(stack_axis, keepdim=True)
    out = mean * _with(coherence, processor.power, operator.pow)
    return out.squeeze(stack_axis) if squeeze else out


def _slant_sum(data, shift):
    """
    Return the traces summed, each read `shift` samples later, linearly
    interpolated, and nothing past its end, as DASCore's loops.
    """
    size = data.shape[-1]
    time = torch.arange(size, dtype=torch.float64, device=data.device)
    sample = time + shift[..., None]
    # Truncated, as int() is; index and weights from one sample, so they
    # agree. Weights in double: torch adds a float to integers in single.
    index = sample.to(torch.int64)
    whole = index.to(torch.float64)
    low, high = (
        torch.take_along_dim(data, (index + x).clamp(0, size - 1), -1) for x in (0, 1)
    )
    value = (1.0 + whole - sample) * low + (sample - whole) * high
    return torch.where(index + 1 < size, value, 0).sum(-2)


@register_kernel("tau_p", "pytorch")
def _tau_p(
    processor, data, *, axes=None, distance=None, dt=None, p_vals=None, uniform=None
):
    """Return the tau-p transform of the gather, distance first, summed in double."""
    dtype = _torch(processor.get_dtype(_numpy(data.dtype)))
    data = data if axes is None else data.permute(axes)
    # Complex data lose their imaginary part, as in DASCore's loops.
    data = _real(processor, data).to(torch.float64)
    # Each slowness reads the gather, then it reversed.
    gathers = torch.stack([data, data.flip(0)])[None]
    channels = torch.arange(data.shape[0], dtype=torch.float64, device=data.device)
    if not uniform:
        offset = _tensor(distance, data.device)
        offset = offset - offset[0]
        offsets = torch.stack([offset, offset[-1] - offset.flip(0)])

    def slowness(p):
        """Return the sums ahead and behind at each slowness."""
        p = p[:, None, None]
        # Multiplied in DASCore's order, so samples round alike.
        span = p * distance * channels if uniform else p * offsets
        return _slant_sum(gathers, span / dt)

    p_vals = _tensor(p_vals, data.device).to(torch.float64)
    out = _mapped(slowness, p_vals, gathers.numel())
    return torch.cat([out[:, 1].flip(0), out[:, 0]]).to(dtype)


@register_kernel("dispersion_phase_shift", "pytorch")
def _dispersion_phase_shift(
    processor, data, *, axes=None, dist=None, live=None, nf=None, step=None, w=None
):
    """Return the phase-shift stack of each velocity and frequency, in double."""
    dtype = _torch(processor.get_dtype(_numpy(data.dtype)))
    data = data if axes is None else data.permute(axes)
    # Padded to a multiple of nf, then decimated; channels first.
    spectra = torch.fft.fft(_fft_input(data, True), n=nf * step)[..., ::step]
    spectra = spectra.to(torch.complex128).movedim(-2, 0)
    if processor.normalize == "phase":
        amp = spectra.abs()
        spectra = torch.where(amp != 0, spectra / amp, 0)
        spectra = torch.where(spectra.isnan(), 0, spectra)
    spectra = spectra[..., live]
    shape = (-1,) + (1,) * (spectra.ndim - 2) + (spectra.shape[-1],)
    dist, w = (_tensor(x, data.device).to(torch.float64) for x in (dist, w))
    phase = torch.outer(dist, w).reshape(shape)
    # Real arithmetic, which inductor fuses; complex it does not.
    real, imag = spectra.real, spectra.imag

    def velocity(v):
        """Return the stack's magnitude at each phase velocity."""
        angle = phase / v.reshape((-1,) + (1,) * phase.ndim)
        cos, sin = angle.cos(), angle.sin()
        return torch.hypot(
            (cos * real - sin * imag).sum(1), (cos * imag + sin * real).sum(1)
        )

    velocities = _tensor(
        np.asarray(processor.phase_velocities, np.float64), data.device
    )
    out = _mapped(velocity, velocities, spectra.numel())
    return (out.movedim(0, -2) / spectra.shape[0]).to(dtype)
