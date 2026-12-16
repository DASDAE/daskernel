"""JAX kernels for DASCore's spectral and domain operations; see `_kernels`."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from dascore.extensions import register_kernel
from dascore.utils import signal
from dascore.utils.tiles import get_tile_plan
from jax import lax

from daskernel.experimental._spectral import _SpectralGain
from daskernel.jax._filters import _refuse_unfinite
from daskernel.jax._kernels import (
    _along,
    _as_float,
    _dft,
    _fft_input,
    _idft,
    _kind,
    _operand,
    _real,
)
from daskernel.jax._signal import _analytic


@register_kernel("correlate_shift", "jax")
def _correlate_shift(processor, data, *, axis=None, step=None):
    """Return the data rolled so zero lag is central, over the step if given."""
    data = jnp.roll(data, data.shape[axis] // 2, axis=axis)
    return data if step is None else _as_float(data) / _operand(step)


def _wrapped_mean(data, size: int, axis: int):
    """Return ndimage's `uniform_filter1d`, ends wrapped, summed in double."""
    pad = [(0, 0)] * data.ndim
    pad[axis] = (size // 2, size - 1 - size // 2)
    dims = [1] * data.ndim
    dims[axis] = size
    padded = jnp.pad(data.astype(np.float64), pad, mode="wrap")
    ones = (1,) * data.ndim
    total = lax.reduce_window(padded, np.float64(0), lax.add, dims, ones, "VALID")
    return (total / size).astype(data.dtype)


@register_kernel("whiten", "jax")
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
    out = jnp.exp(1j * jnp.angle(data))
    if window is not None:
        amp = jnp.abs(data)
        smooth = _wrapped_mean(amp, window, axis)
        if (level := processor.water_level) is not None:
            floor = (level * jnp.max(smooth)).astype(smooth.dtype)
            smooth = jnp.where(smooth < floor, floor, smooth)
        out = amp / smooth * out
    if env is not None:
        out = out * env
    return _idft(processor, out, **idft) if transform else out


@register_kernel("slope_filter", "jax")
def _slope_filter(processor, data, *, dft=None, idft=None, mask=None, transform=None):
    """Return the data masked in the 2D Fourier domain."""
    if transform:
        data = _dft(processor, data, **dft)
    data = data * mask
    return _real(processor, _idft(processor, data, **idft)) if transform else data


@register_kernel("phase_weighted_stack", "jax")
def _phase_weighted_stack(
    processor, data, *, squeeze=None, stack_axis=None, transform_axis=None
):
    """Return the mean along the stack axis, weighted by its phases' coherence."""
    real = processor.get_dtype(np.dtype(data.dtype))
    analytic = _analytic(data, transform_axis, np.result_type(real, np.complex64))
    unit = analytic / jnp.maximum(jnp.abs(analytic), np.finfo(real).eps)
    coherence = jnp.abs(jnp.mean(unit, axis=stack_axis, keepdims=True))
    mean = jnp.mean(_as_float(data), axis=stack_axis, keepdims=True)
    out = mean * coherence**processor.power
    return jnp.squeeze(out, axis=stack_axis) if squeeze else out


def _slant_sum(data, offsets, dt):
    """
    Return the traces summed, each read `offsets / dt` samples later, linearly
    interpolated, and nothing past its end, as DASCore's loops.
    """
    size = data.shape[1]
    sample = jnp.arange(size, dtype=np.float64) + (offsets / dt)[:, None]
    # Truncated, as int() is; computed once, so XLA can't round the
    # gathers' copy apart from the weights'.
    sample, index = lax.optimization_barrier((sample, sample.astype(np.int64)))
    low, high = (
        jnp.take_along_axis(data, index + x, axis=1, mode="clip") for x in (0, 1)
    )
    value = (1.0 + index - sample) * low + (sample - index) * high
    return jnp.sum(jnp.where(index + 1 < size, value, 0), axis=0)


@register_kernel("tau_p", "jax")
def _tau_p(
    processor, data, *, axes=None, distance=None, dt=None, p_vals=None, uniform=None
):
    """Return the tau-p transform of the gather, distance first, summed in double."""
    dtype = processor.get_dtype(np.dtype(data.dtype))
    data = data if axes is None else jnp.transpose(data, axes)
    # Complex data lose their imaginary part, as in DASCore's loops.
    data = jnp.real(data).astype(np.float64)
    if uniform and distance < 0:  # counted from the nearest channel
        data, distance = data[::-1], -distance
    channels = jnp.arange(data.shape[0])
    offset = None if uniform else distance - distance.min()

    def slowness(p):
        """Return the sums at a slowness and at its negative, reversed."""
        if uniform:
            ahead = behind = p * distance * channels
        else:
            ahead, behind = p * offset, p * (offset.max() - offset)[::-1]
        return _slant_sum(data, ahead, dt), _slant_sum(data[::-1], behind, dt)

    ahead, behind = lax.map(slowness, jnp.asarray(p_vals))
    return jnp.concatenate([behind[::-1], ahead]).astype(dtype)


@register_kernel("dispersion_phase_shift", "jax")
def _dispersion_phase_shift(
    processor, data, *, axes=None, dist=None, live=None, nf=None, step=None, w=None
):
    """Return the phase-shift stack of each velocity and frequency, in double."""
    dtype = processor.get_dtype(np.dtype(data.dtype))
    data = data if axes is None else jnp.transpose(data, axes)
    # Padded to a multiple of nf, then decimated; channels first.
    spectra = jnp.fft.fft(_fft_input(data, True), n=nf * step)[..., ::step]
    spectra = jnp.moveaxis(spectra.astype(np.complex128), -2, 0)
    if processor.normalize == "phase":
        amp = jnp.abs(spectra)
        spectra = jnp.where(amp != 0, spectra / amp, 0)
        spectra = jnp.where(jnp.isnan(spectra), 0, spectra)
    spectra = spectra[..., live]
    shape = (-1,) + (1,) * (spectra.ndim - 2) + (spectra.shape[-1],)
    phase = jnp.reshape(jnp.outer(dist, w), shape)

    def velocity(v):
        """Return the stack's magnitude at a phase velocity."""
        return jnp.abs(jnp.sum(jnp.exp(1j * (phase / v)) * spectra, axis=0))

    velocities = jnp.asarray(processor.phase_velocities, np.float64)
    out = jnp.moveaxis(lax.map(velocity, velocities), 0, -2) / spectra.shape[0]
    return out.astype(dtype)


def _centre_phase(cycles, sizes, steps, dtype):
    """Return the factor which scales spectra and refers their phase to the centre."""
    ndim = len(sizes)
    factor = np.prod(steps).astype(dtype)
    for axis, per_sample, size in zip(range(-ndim, 0), cycles, sizes):
        phase = jnp.exp(2j * np.pi * per_sample * (size // 2)).astype(dtype)
        factor = factor * _along(phase, axis, ndim)
    return factor


def _tiles(data, axes, size, stride):
    """
    Return the tiles `TileApply` cuts, zeros past the data: the windowed axes
    last, as tile counts, then their samples.
    """
    plan = get_tile_plan(tuple(data.shape[x] for x in axes), size, stride)
    batch = data.ndim - len(axes)
    data = jnp.moveaxis(data, axes, range(batch, data.ndim))
    for axis, n, z, st, m, g in zip(
        range(batch, data.ndim), plan.shape, size, stride, plan.margin, plan.grid
    ):
        index = np.arange(g)[:, None] * st - m + np.arange(z)
        index = np.where((index >= 0) & (index < n), index, n)
        data = jnp.take(data, index, axis=axis, mode="fill", fill_value=0)
        data = jnp.moveaxis(data, axis + 1, -1)
    return data


def _linear_detrend(data, axis: int):
    """Return data less their least-squares line along an axis, as scipy's."""
    n = data.shape[axis]
    dx = np.arange(n) - (n - 1) / 2
    # One sample: no slope, and scipy leaves zero.
    weights = (dx / (dx @ dx or 1)).astype(np.finfo(data.dtype).dtype)
    slope = jnp.sum(data * _along(weights, axis, data.ndim), axis, keepdims=True)
    mean = jnp.mean(data, axis, keepdims=True)
    return data - mean - slope * _along(dx.astype(weights.dtype), axis, data.ndim)


@register_kernel("stft", "jax")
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
    dtype = np.dtype(data.dtype)
    # scipy's detrend makes double of all but single and double.
    if processor.detrend and dtype.char not in "fdFD":
        dtype = np.dtype(np.float64)
    out = np.result_type(dtype, np.complex64)
    data = data.astype(np.finfo(out).dtype if real else out)
    tiles = _tiles(data, axes, size, stride)
    tail = tuple(range(-len(axes), 0))
    if processor.detrend:
        _refuse_unfinite(data)
        for axis in tail:
            tiles = _linear_detrend(tiles, axis)
    window = signal.get_window_nd(processor.taper_window, size)
    tiles = tiles * window.astype(np.finfo(out).dtype)
    spectra = (jnp.fft.rfftn if real else jnp.fft.fftn)(tiles, s=nffts, axes=tail)
    if centred := (tail[:-1] if real else tail):
        spectra = jnp.fft.fftshift(spectra, axes=centred)
    spectra = spectra * _centre_phase(cycles, size, steps, out)
    # The frequencies where the windowed axes were, the tile counts last.
    ndim = data.ndim
    found = range(ndim - len(axes), ndim + len(axes))
    return jnp.moveaxis(spectra, found, (*range(ndim, ndim + len(axes)), *axes))


def _reassemble(stack, offset_axes, shape, size, starts, tile_axes, weights):
    """Return DASCore's `reassemble`: tiles under the weights, added at their starts."""
    ndim = len(tile_axes)
    stack = jnp.moveaxis(stack, (*tile_axes, *offset_axes), range(2 * ndim))
    batch = stack.shape[2 * ndim :]
    weights = jnp.asarray(weights).astype(np.finfo(stack.dtype).dtype)
    stack = stack * jnp.reshape(weights, (*size, *(1,) * len(batch)))
    # Each sample's flat index in the output; those outside it, to a spare.
    count = int(np.prod(shape))
    index, inside = 0, True
    for axis, (start, z, n) in enumerate(zip(starts, size, shape)):
        place = jnp.asarray(start)[:, None] + np.arange(z)
        form = [1] * 2 * ndim
        form[axis], form[ndim + axis] = -1, z
        index = index * n + jnp.reshape(place, form)
        inside = inside & jnp.reshape((place >= 0) & (place < n), form)
    index = jnp.broadcast_to(jnp.where(inside, index, count), stack.shape[: 2 * ndim])
    out = jnp.zeros((count + 1, *batch), stack.dtype)
    out = out.at[jnp.ravel(index)].add(jnp.reshape(stack, (-1, *batch)))
    out = jnp.reshape(out[:count], (*shape, *batch))
    return jnp.moveaxis(out, range(ndim), tile_axes)


@register_kernel("istft", "jax")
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
    spectra = jnp.moveaxis(data, centres, tail)
    spectra = jnp.moveaxis(spectra, (*swap, *tail), (*tail, *swap))
    spectra = spectra / _centre_phase(cycles, sizes, steps, spectra.dtype)
    if centred := (tail[:-1] if real else tail):
        spectra = jnp.fft.ifftshift(spectra, axes=centred)
    inverse = jnp.fft.irfftn if real else jnp.fft.ifftn
    stack = inverse(spectra, s=nffts, axes=tail)
    # Zero padded past the window, which is its first samples.
    stack = stack[(..., *(slice(0, x) for x in sizes))]
    tiles = (offset_axes, shape, size, starts, tile_axes, weights)
    return _reassemble(stack, *tiles)


@register_kernel(_SpectralGain, "jax")
def _spectral_gain(processor, data, *, axes=None, **plan):
    """Return the data with their real spectrum over `axes` multiplied by the gain."""
    if _kind(data.dtype) == "c":
        parts = (jnp.real(data), jnp.imag(data))
        real, imag = (_spectral_gain(processor, x, axes=axes, **plan) for x in parts)
        return real + 1j * imag
    spectrum = jnp.fft.rfftn(_fft_input(data, False), axes=axes)
    gain = jnp.asarray(processor._gain(jnp, **plan), spectrum.real.dtype)
    out = jnp.fft.irfftn(spectrum * gain, s=[data.shape[x] for x in axes], axes=axes)
    return out.astype(processor.get_dtype(np.dtype(data.dtype)))
