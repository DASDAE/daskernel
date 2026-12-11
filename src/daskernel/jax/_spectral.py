"""JAX kernels for DASCore's spectral and domain operations; see `_kernels`."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from dascore.extensions import register_kernel
from jax import lax

from daskernel.jax._kernels import _as_float, _dft, _fft_input, _idft, _operand, _real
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
    channels = jnp.arange(data.shape[0])
    offset = None if uniform else distance - distance[0]

    def slowness(p):
        """Return the sums at a slowness and at its negative, reversed."""
        if uniform:
            ahead = behind = p * distance * channels
        else:
            ahead, behind = p * offset, p * (offset[-1] - offset[::-1])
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
