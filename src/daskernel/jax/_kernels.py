"""
JAX kernels for DASCore's operations.

Each is ``kernel(processor, data, **plan)`` with the keys of the plans DASCore
makes for the operation, each optional, and returns the dtype NumPy's kernel
would. None branches on the data, so each traces with `jax.jit`.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
from dascore.extensions import register_kernel
from jax import lax


def _kind(dtype) -> str:
    """Return the NumPy kind of a dtype: b, i, u, f or c."""
    return np.dtype(dtype).kind


def _along(vector, axis: int, ndim: int):
    """Return a vector shaped to broadcast along one axis of an array."""
    shape = [1] * ndim
    shape[axis] = -1
    return jnp.reshape(vector, shape)


def _operand(value):
    """Return a number as NumPy would apply it: a NumPy scalar sets the dtype."""
    return jnp.asarray(value) if isinstance(value, np.generic) else value


# --- Complex parts


@register_kernel("abs", "jax")
def _abs(processor, data):
    """Return the magnitude of every sample."""
    return jnp.abs(data)


@register_kernel("real", "jax")
def _real(processor, data):
    """Return the real part; real data come back as they are, a no-op."""
    return jnp.real(data) if _kind(data.dtype) == "c" else data


@register_kernel("imag", "jax")
def _imag(processor, data):
    """Return the imaginary part, which is zeros of their own dtype for real data."""
    return jnp.imag(data) if _kind(data.dtype) == "c" else jnp.zeros_like(data)


@register_kernel("conj", "jax")
def _conj(processor, data):
    """Return the conjugate; real data come back as they are, a no-op."""
    return jnp.conj(data) if _kind(data.dtype) == "c" else data


@register_kernel("angle", "jax")
def _angle(processor, data):
    """Return the phase angle, in the dtype NumPy's angle gives."""
    if _kind(data.dtype) == "c":
        return jnp.angle(data)
    # Not one rule: bool gives float64 and int8 float16, as NumPy promotes.
    dtype = np.angle(np.empty(0, data.dtype)).dtype
    real = data.astype(dtype)
    return jnp.arctan2(jnp.zeros_like(real), real)


# --- Trends and tapers


@register_kernel("detrend", "jax")
def _detrend(processor, data, *, axis=None):
    """
    Return the data less a constant or linear trend, fit to their non-NaN samples.

    As DASCore's NumPy kernel: where any sample is NaN, a trace too short for
    the fit comes back NaN; where none is, scipy's fit of one sample is flat,
    and scipy subtracts a constant trend in the data's dtype.
    """
    dtype = np.dtype(processor.get_dtype(np.dtype(data.dtype)))
    values = data.astype(np.result_type(dtype, np.float64))
    valid = ~jnp.isnan(values)
    y = jnp.where(valid, values, 0)
    count = jnp.sum(valid, axis=axis, keepdims=True)
    trend = jnp.sum(y, axis=axis, keepdims=True) / count
    if processor.type == "constant":
        kept = data.astype(dtype) - trend.astype(dtype)
        # With NaN, DASCore's own fit subtracts in double.
        return jnp.where(jnp.all(valid), kept, (values - trend).astype(dtype))
    x = _along(jnp.arange(data.shape[axis], dtype=np.float64), axis, data.ndim)
    x_mean = jnp.sum(x * valid, axis=axis, keepdims=True) / count
    dx = jnp.where(valid, x - x_mean, 0)
    spread = jnp.sum(dx * dx, axis=axis, keepdims=True)
    slope = jnp.sum(dx * y, axis=axis, keepdims=True) / spread
    flat = (spread == 0) & jnp.all(valid)
    trend = trend + jnp.where(flat, 0, slope) * (x - x_mean)
    return (values - trend).astype(dtype)


def _as_float(data):
    """Return data which cannot hold a fraction as float64, as NumPy promotes."""
    return data if _kind(data.dtype) in "fc" else data.astype(np.float64)


@register_kernel("taper", "jax")
def _taper(processor, data, *, axis=None, start=None, stop=None, head=None, tail=None):
    """Return the data, as floats, with their ends scaled by the ramps."""
    data = _as_float(data)
    envelope = jnp.ones(data.shape[axis], np.float64)
    if head is not None:
        envelope = envelope.at[:start].set(jnp.ravel(head))
    if tail is not None:
        envelope = envelope.at[stop:].set(jnp.ravel(tail))
    # Scaled in double, as the ramps are, then kept in the data's precision.
    return (data * _along(envelope, axis, data.ndim)).astype(data.dtype)


# --- Pass filter


def _section_states(sos):
    """
    Return the steady state of each section's step response, as scipy's
    `sosfilt_zi` does, solving each section's two equations in closed form.
    """
    states, scale = [], 1.0
    # Each section's leading denominator coefficient is one, as scipy requires.
    for b0, b1, b2, _, a1, a2 in (sos[x] for x in range(sos.shape[0])):
        rhs0, rhs1 = b1 - a1 * b0, b2 - a2 * b0
        determinant = 1 + a1 + a2
        first = (rhs0 + rhs1) / determinant
        second = ((1 + a1) * rhs1 - a2 * rhs0) / determinant
        states.append(scale * jnp.stack([first, second]))
        scale = scale * (b0 + b1 + b2) / (1 + a1 + a2)
    return jnp.stack(states)


def _sosfilt(sos, x, states):
    """
    Return traces filtered along their first axis by second-order sections.

    `x` is (samples, traces) and `states` (sections, 2, traces); the sections
    run in transposed direct form II, in the order scipy's loop runs them.
    """
    count = sos.shape[0]

    def sample(carry, value):
        new = []
        for index in range(count):
            b0, b1, b2, _, a1, a2 = (sos[index, k] for k in range(6))
            first, second = carry[index]
            out = b0 * value + first
            new.append((b1 * value - a1 * out + second, b2 * value - a2 * out))
            value = out
        return tuple(new), value

    carry = tuple((states[x, 0], states[x, 1]) for x in range(count))
    return lax.scan(sample, carry, x)[1]


def _odd_extension(x, edge: int):
    """Return traces extended at both ends by `edge` samples, reflected oddly."""
    left = 2 * x[:1] - x[edge:0:-1]
    right = 2 * x[-1:] - x[-2 : -edge - 2 : -1]
    return jnp.concatenate([left, x, right])


@functools.partial(jax.jit, static_argnames=("edge",))
def _filtfilt(sos, x, *, edge: int):
    """Return traces filtered forward and back, as scipy's `sosfiltfilt` does."""
    dtype = np.result_type(x.dtype, sos.dtype)
    # The states worked out in double: single sections lose them to
    # cancellation. The data are extended in their own dtype, as scipy does.
    states = _section_states(sos.astype(np.float64)).astype(dtype)[..., None]
    extended = _odd_extension(x, edge).astype(dtype)
    sos = sos.astype(dtype)
    forward = _sosfilt(sos, extended, states * extended[0])
    back = _sosfilt(sos, forward[::-1], states * forward[-1])[::-1]
    return back[edge : back.shape[0] - edge]


@jax.jit
def _forward(sos, x):
    """Return traces filtered forward from rest, as scipy's `sosfilt` does."""
    dtype = np.result_type(x.dtype, sos.dtype)
    sos = sos.astype(dtype)
    states = jnp.zeros((sos.shape[0], 2, x.shape[1]), dtype)
    return _sosfilt(sos, x.astype(dtype), states)


def _edge(sos, sections: int):
    """
    Return the padding scipy's `sosfiltfilt` gives each end, or None while
    the sections are traced: three times the taps, one fewer for each
    first-order section.
    """
    try:
        sos = np.asarray(sos)
    except jax.errors.TracerArrayConversionError:
        return None
    first_order = min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())
    return 3 * (2 * sections + 1 - int(first_order))


def _zero_phase(sos, x):
    """Return `_filtfilt` with scipy's padding, worked out from the sections."""
    sections, samples = sos.shape[0], x.shape[0]
    edge = _edge(sos, sections)
    if edge is not None:
        if samples <= edge:
            msg = (
                "The length of the input vector x must be greater than "
                f"padlen, which is {edge}."
            )
            raise ValueError(msg)
        return _filtfilt(jnp.asarray(sos), x, edge=edge)
    # Traced, the sections are unknown. DASCore's Butterworth designs hold no
    # more than one first-order section, an odd order's: a branch for none
    # and one for one, chosen by the sections when it runs.
    widest = 3 * (2 * sections + 1)
    if samples <= widest:
        # A compiled run fails here, and runs eagerly where the padding is known.
        raise ValueError("Too few samples to pad while the sections are traced.")
    first_order = jnp.minimum(jnp.sum(sos[:, 2] == 0), jnp.sum(sos[:, 5] == 0))
    branches = [functools.partial(_filtfilt, edge=widest - 3 * x) for x in (0, 1)]
    return lax.switch(first_order, branches, sos, x)


@register_kernel("pass_filter", "jax")
def _pass_filter(processor, data, *, axis=None, sos=None):
    """Return the data filtered along the axis, once or forward and back."""
    moved = jnp.moveaxis(data, axis, 0)
    x = moved.reshape(moved.shape[0], -1)
    out = _zero_phase(sos, x) if processor.zerophase else _forward(sos, x)
    out = out.astype(processor.get_dtype(np.dtype(data.dtype)))
    return jnp.moveaxis(out.reshape(out.shape[:1] + moved.shape[1:]), 0, axis)


# --- Fourier transforms


def _fft_input(data, complex_input: bool):
    """Return data in the dtype NumPy's FFT takes them in: half as single."""
    kind = _kind(data.dtype)
    if kind == "c":
        return data
    single = kind == "f" and np.dtype(data.dtype).itemsize <= 4
    if single:
        dtype = np.complex64 if complex_input else np.float32
    elif complex_input:
        dtype = np.complex128
    elif kind == "f":
        return data
    else:
        dtype = np.float64
    return data.astype(dtype)


@register_kernel("dft", "jax")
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
    if real and _kind(data.dtype) == "c":
        # The error scipy's real transform, which NumPy data take, raises.
        raise TypeError("x must be a real sequence")
    if pad_width is not None:
        data = jnp.pad(data, pad_width)
    transform = jnp.fft.rfftn if real else jnp.fft.fftn
    data = transform(_fft_input(data, not real), axes=axes) * _operand(step)
    # The one-sided axis of a real transform is not centred.
    if shifted := (axes[:-1] if real else axes):
        data = jnp.fft.fftshift(data, axes=shifted)
    if divisor is None:
        return data
    amplitude = jnp.abs(data)
    if scale is not None:
        amplitude = amplitude * _operand(scale)
    out = (amplitude * amplitude if square else amplitude) / _operand(divisor)
    if db is None:
        return out
    # No higher a floor than double's, whatever the precision.
    floor = min(float(jnp.finfo(out.dtype).eps), float(np.finfo(np.float64).eps))
    return db * jnp.log10(out + floor)


@register_kernel("idft", "jax")
def _idft(
    processor, data, *, axes=None, indexer=None, real=None, sizes=None, step=None
):
    """Return the unscaled, uncentred inverse transform, trimmed of padding."""
    data = data / _operand(step)
    if axes:
        if shifted := (axes[:-1] if real else axes):
            data = jnp.fft.ifftshift(data, axes=shifted)
        inverse = jnp.fft.irfftn if real else jnp.fft.ifftn
        data = inverse(_fft_input(data, True), s=sizes, axes=axes)
    return data if indexer is None else data[indexer]
