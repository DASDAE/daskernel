"""PyTorch kernels for DASCore's spectral and domain operations; see `_kernels`."""

from __future__ import annotations

import operator

import numpy as np
import torch
from dascore.extensions import register_kernel
from dascore.utils import signal
from dascore.utils.tiles import get_tile_plan
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from torch.nn import functional

from daskernel.experimental._spectral import _SpectralGain
from daskernel.pytorch._kernels import (
    _along,
    _as_float,
    _dft,
    _fft_input,
    _idft,
    _numpy,
    _real,
    _refuse,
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
    if uniform and distance < 0:  # counted from the nearest channel
        data, distance = data.flip(0), -distance
    # Each slowness reads the gather, then it reversed.
    gathers = torch.stack([data, data.flip(0)])[None]
    channels = torch.arange(data.shape[0], dtype=torch.float64, device=data.device)
    if not uniform:
        offset = _tensor(distance, data.device)
        offset = offset - offset.min()
        offsets = torch.stack([offset, (offset.max() - offset).flip(0)])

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


def _centre_phase(cycles, sizes, steps, dtype, device):
    """Return the factor which scales spectra and refers their phase to the centre."""
    ndim = len(sizes)
    factor = _tensor(np.prod(steps).astype(_numpy(dtype)), device)
    for axis, per_sample, size in zip(range(-ndim, 0), cycles, sizes):
        cycle = _tensor(per_sample, device)
        phase = torch.exp(2j * np.pi * cycle * (size // 2)).to(dtype)
        factor = factor * _along(phase, axis, ndim)
    return factor


def _tiles(data, axes, size, stride):
    """
    Return the tiles `TileApply` cuts, zeros past the data: the windowed axes
    last, as tile counts, then their samples.
    """
    plan = get_tile_plan(tuple(data.shape[x] for x in axes), size, stride)
    batch = data.ndim - len(axes)
    data = data.movedim(axes, tuple(range(batch, data.ndim)))
    pad = zip(plan.margin, plan.extended, plan.shape)
    widths = [(m, e - n - m) for m, e, n in pad][::-1]
    data = functional.pad(data, [x for pair in widths for x in pair])
    for axis, z, st in zip(range(batch, data.ndim), size, stride):
        data = data.unfold(axis, z, st)
    return data


def _linear_detrend(data, axis: int):
    """Return data less their least-squares line along an axis, as scipy's."""
    n = data.shape[axis]
    dx = np.arange(n) - (n - 1) / 2
    # One sample: no slope, and scipy leaves zero.
    weights = dx / (dx @ dx or 1)
    real = np.finfo(_numpy(data.dtype)).dtype
    weights, dx = (
        _along(_tensor(x.astype(real), data.device), axis, data.ndim)
        for x in (weights, dx)
    )
    slope = (data * weights).sum(axis, keepdim=True)
    return data - data.mean(axis, keepdim=True) - slope * dx


@register_kernel("stft", "pytorch")
def _stft(
    processor,
    data,
    *,
    axes=None,
    cycles=None,
    nffts=None,
    real=None,
    size=None,
    steps=None,
    stride=None,
):
    """Return each window's spectrum, its phase referred to its centre."""
    dtype = _numpy(data.dtype)
    # scipy's detrend makes double of all but single and double.
    if processor.detrend and dtype.char not in "fdFD":
        dtype = np.dtype(np.float64)
    out = np.result_type(dtype, np.complex64)
    data = data.to(_torch(np.finfo(out).dtype if real else out))
    tiles = _tiles(data, axes, size, stride)
    tail = tuple(range(-len(axes), 0))
    if processor.detrend:
        _refuse(~data.isfinite(), "array must not contain infs or NaNs")
        for axis in tail:
            tiles = _linear_detrend(tiles, axis)
    window = signal.get_window_nd(processor.taper_window, size)
    tiles = tiles * _tensor(window.astype(np.finfo(out).dtype), data.device)
    transform = torch.fft.rfftn if real else torch.fft.fftn
    spectra = transform(tiles, s=nffts, dim=tail)
    if centred := (tail[:-1] if real else tail):
        spectra = torch.fft.fftshift(spectra, dim=centred)
    spectra = spectra * _centre_phase(cycles, size, steps, spectra.dtype, data.device)
    # The frequencies where the windowed axes were, the tile counts last.
    ndim = data.ndim
    found = tuple(range(ndim - len(axes), ndim + len(axes)))
    return spectra.movedim(found, (*range(ndim, ndim + len(axes)), *axes))


def _reassemble(stack, offset_axes, shape, size, starts, tile_axes, weights):
    """Return DASCore's `reassemble`: tiles under the weights, added at their starts."""
    ndim, device = len(tile_axes), stack.device
    stack = stack.movedim((*tile_axes, *offset_axes), tuple(range(2 * ndim)))
    batch = stack.shape[2 * ndim :]
    real = _torch(np.finfo(_numpy(stack.dtype)).dtype)
    weights = _tensor(weights, device).to(real)
    stack = stack * weights.reshape(*size, *(1,) * len(batch))
    # Each sample's flat index in the output; those outside it, to a spare.
    count = int(np.prod(shape))
    index, inside = 0, True
    for axis, (start, z, n) in enumerate(zip(starts, size, shape)):
        place = _tensor(start, device)[:, None] + torch.arange(z, device=device)
        form = [1] * 2 * ndim
        form[axis], form[ndim + axis] = -1, z
        index = index * n + place.reshape(form)
        inside = inside & ((place >= 0) & (place < n)).reshape(form)
    index = torch.where(inside, index, count).expand(stack.shape[: 2 * ndim])
    out = stack.new_zeros((count + 1, *batch))
    out = out.index_add(0, index.reshape(-1), stack.reshape(-1, *batch))
    return out[:count].reshape(*shape, *batch).movedim(tuple(range(ndim)), tile_axes)


@register_kernel("istft", "pytorch")
def _istft(
    processor,
    data,
    *,
    centres=None,
    cycles=None,
    nffts=None,
    offset_axes=None,
    real=None,
    shape=None,
    size=None,
    sizes=None,
    starts=None,
    steps=None,
    strides=None,
    swap=None,
    tile_axes=None,
    weights=None,
):
    """Return each window's inverse, blended back under the dual taper."""
    tail = tuple(range(-len(centres), 0))
    spectra = data.movedim(centres, tail).movedim((*swap, *tail), (*tail, *swap))
    phase = _centre_phase(cycles, sizes, steps, spectra.dtype, data.device)
    spectra = spectra / phase
    if centred := (tail[:-1] if real else tail):
        spectra = torch.fft.ifftshift(spectra, dim=centred)
    inverse = torch.fft.irfftn if real else torch.fft.ifftn
    stack = inverse(spectra, s=nffts, dim=tail)
    # Zero padded past the window, which is its first samples.
    stack = stack[(..., *(slice(0, x) for x in sizes))]
    tiles = (offset_axes, shape, size, starts, tile_axes, weights)
    return _reassemble(stack, *tiles)


@register_kernel(_SpectralGain, "pytorch")
def _spectral_gain(processor, data, *, axes=None, **plan):
    """Return the data with their real spectrum over `axes` multiplied by the gain."""
    # NumPy's eagerly; compiled, they are tensors already.
    numpy = {k: v for k, v in plan.items() if isinstance(v, np.ndarray)}
    plan |= {k: _tensor(v, data.device) for k, v in numpy.items()}
    if data.is_complex():
        parts = (data.real, data.imag)
        real, imag = (_spectral_gain(processor, x, axes=axes, **plan) for x in parts)
        return real + 1j * imag
    spectrum = torch.fft.rfftn(_fft_input(data, False), dim=axes)
    gain = processor._gain(torch, **plan).to(spectrum.real.dtype)
    out = torch.fft.irfftn(spectrum * gain, s=[data.shape[x] for x in axes], dim=axes)
    return out.to(_torch(processor.get_dtype(_numpy(data.dtype))))
