"""
JAX kernels for DASCore's window and notch filters; see `_kernels`.

The median and Hampel filters have none: scipy's medians of windows holding
NaN follow its selection algorithm, and sorting windows takes their size
times the data's memory.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from dascore.extensions import register_kernel
from jax import lax
from scipy.signal import savgol_coeffs

from daskernel.jax._kernels import _filtfilt

# ndimage's boundary modes, as jnp.pad's.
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
    size, half = len(weights), len(weights) // 2
    pad = [(0, 0)] * (x.ndim - 1) + [(half + origin, size - half - 1 - origin)]
    extra = {"constant_values": cval} if _PADS[mode] == "constant" else {}
    padded = jnp.pad(x, pad, mode=_PADS[mode], **extra)
    taps = [padded[..., k : k + x.shape[-1]] for k in range(size)]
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
    dtype = np.dtype(data.dtype)
    if dtype.kind == "c":
        # Each part on its own, as scipy filters complex data.
        real = _ndimage(jnp.real(data), passes, np.real(cval))
        return lax.complex(real, _ndimage(jnp.imag(data), passes, np.imag(cval)))
    if dtype == np.float16:
        raise RuntimeError(f"array type {dtype!r} not supported")
    store = np.uint8 if dtype.kind == "b" else dtype
    for axis, weights, mode in passes:
        x = jnp.moveaxis(data, axis, -1).astype(np.float64)
        out = _correlate(x, weights, mode, float(cval))
        if dtype.kind in "biu":
            out = out.astype(np.int64)
        data = jnp.moveaxis(out.astype(store), -1, axis)
    return data.astype(dtype)


@register_kernel("gaussian_filter", "jax")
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


@register_kernel("sobel_filter", "jax")
def _sobel_filter(processor, data, *, axis=None):
    """Return the Sobel gradient along the axis, smoothed along the others."""
    mode = processor.mode
    others = [(x, _SMOOTH, mode) for x in range(data.ndim) if x != axis]
    return _ndimage(data, [(axis, _DIFFERENCE, mode), *others], processor.cval)


def _refuse_unfinite(edges):
    """Raise as scipy's fit of the edges does if they hold NaN or inf, unless traced."""
    try:
        finite = np.isfinite(np.asarray(edges)).all()
    except jax.errors.TracerArrayConversionError:
        return
    if not finite:
        raise ValueError("array must not contain infs or NaNs")


def _savgol(x, length: int, order: int, mode: str, cval):
    """Return scipy's `savgol_filter` of float64 data along their last axis."""
    weights = savgol_coeffs(length, order)[::-1]
    # As `convolve1d`, an even window one sample later.
    origin = -1 + length % 2
    if mode != "interp":
        return _correlate(x, weights, mode, cval, origin)
    if length > x.shape[-1]:
        msg = (
            "If mode is 'interp', window_length must be less than or equal to "
            "the size of x."
        )
        raise ValueError(msg)
    out = _correlate(x, weights, "constant", 0.0, origin)
    # The ends: polynomials fit to the first and last windows.
    half = length // 2
    first, last = x[..., :length], x[..., -length:]
    _refuse_unfinite(jnp.concatenate([first, last], axis=-1))
    # The fit's hat matrix, from an orthonormal basis of scaled powers.
    basis, _ = np.linalg.qr(np.vander(np.linspace(-1, 1, length), order + 1))
    hat = basis @ basis.T
    head = first @ hat[:half].T
    tail = last @ hat[length - half :].T
    n = x.shape[-1]
    return out.at[..., :half].set(head).at[..., n - half :].set(tail)


_SAVGOL_MODES = ("mirror", "constant", "nearest", "interp", "wrap")


@register_kernel("savgol_filter", "jax")
def _savgol_filter(processor, data, *, axes=None, size=None):
    """Return the data filtered along each axis in turn, as scipy's `savgol_filter`."""
    mode = processor.mode
    if mode not in _SAVGOL_MODES:
        msg = "mode must be 'mirror', 'constant', 'nearest' 'wrap' or 'interp'."
        raise ValueError(msg)
    dtype = processor.get_dtype(np.dtype(data.dtype))
    # scipy keeps single data single between axes, and makes others double;
    # complex data lose their imaginary part.
    work = np.float32 if np.dtype(data.dtype) == np.float32 else np.float64
    data = jnp.real(data).astype(work)
    for axis in axes:
        x = jnp.moveaxis(data, axis, -1).astype(np.float64)
        out = _savgol(x, size[axis], processor.polyorder, mode, processor.cval)
        data = jnp.moveaxis(out.astype(work), -1, axis)
    return data.astype(dtype)


@register_kernel("wiener_filter", "jax")
def _wiener_filter(processor, data, *, axes=None, size=None):
    """Return the data Wiener filtered by the window's mean and variance, as scipy's."""
    dtype = processor.get_dtype(np.dtype(data.dtype))
    work = np.result_type(data.dtype, np.float64)
    count = float(math.prod(size))
    pad = [(x // 2, (x - 1) // 2) for x in size]

    def mean(x):
        """Return the mean of each window, zero padded, as scipy's `correlate`."""
        x = x.astype(work)
        ones = (1,) * x.ndim
        return lax.reduce_window(x, work.type(0), lax.add, size, ones, pad) / count

    local = mean(data)
    # Squared in the data's dtype, as NumPy does.
    variance = mean(data * data) - local * local
    noise = jnp.mean(variance) if processor.noise is None else processor.noise
    out = (data.astype(work) - local) * (1 - noise / variance) + local
    return jnp.where(variance < noise, local, out).astype(dtype)


@register_kernel("notch_filter", "jax")
def _notch_filter(processor, data, *, filters=None):
    """Return the data with each notch run forward and back, as scipy's `filtfilt`."""
    dtype = processor.get_dtype(np.dtype(data.dtype))
    for axis, b, a in filters:
        # One section, normalized as iirnotch makes it.
        sos = jnp.concatenate([jnp.asarray(b), jnp.asarray(a)])[None]
        edge = 3 * max(len(b), len(a))
        moved = jnp.moveaxis(data, axis, 0)
        if moved.shape[0] <= edge:
            msg = (
                "The length of the input vector x must be greater than "
                f"padlen, which is {edge}."
            )
            raise ValueError(msg)
        out = _filtfilt(sos, moved.reshape(moved.shape[0], -1), edge=edge)
        data = jnp.moveaxis(out.reshape(moved.shape), 0, axis)
    return data.astype(dtype)
