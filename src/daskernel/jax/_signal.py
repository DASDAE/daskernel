"""JAX kernels for DASCore's signal operations; see `_kernels`."""

from __future__ import annotations

import functools

import jax.numpy as jnp
import numpy as np
from dascore.extensions import register_kernel
from dascore.utils.array_api import warn_numpy_fallback
from jax import lax

from daskernel.jax._kernels import _along, _as_float, _kind, _operand


def _single(dtype) -> bool:
    """Whether a dtype is single precision, real or complex."""
    return np.dtype(dtype).char in "fF"


# --- Rearranging


@register_kernel("flip", "jax")
def _flip(processor, data, *, axes=None):
    """Return the data mirrored along the axes; the data if there are none."""
    return jnp.flip(data, axis=axes) if axes else data


@register_kernel("roll", "jax")
def _roll(processor, data, *, axis=None, shift=None):
    """Return the data rolled along the axis."""
    return jnp.roll(data, shift, axis=axis)


# --- Scaling


def _window(data, size: int, axis: int, op):
    """Return `op` reduced over the window centred on each sample, ends reflected."""
    pad = [(0, 0)] * data.ndim
    pad[axis] = (size // 2, size // 2)
    dims = [1] * data.ndim
    dims[axis] = size
    padded = jnp.pad(data, pad, mode="symmetric")
    zero = data.dtype.type(0)
    return lax.reduce_window(padded, zero, op, dims, (1,) * data.ndim, "VALID")


def _windowed_norm(data, axis: int, norm: str, window: int):
    """Return each sample divided by a norm of the window centred on it."""
    # Half precision widens, as scipy's filters do.
    data = _as_float(data)
    data = data.astype(np.result_type(data.dtype, np.float32))
    if not data.shape[axis]:
        return data
    valid = jnp.isfinite(data)
    magnitude = jnp.abs(jnp.where(valid, data, 0))
    if norm == "max":
        divisor = _window(magnitude, window, axis, lax.max)
    else:
        order = int(norm[-1])
        # A mean of the finite samples: RMS or mean absolute value.
        summed = _window(magnitude ** float(order), window, axis, lax.add)
        counted = _window(valid.astype(summed.dtype), window, axis, lax.add)
        divisor = (summed / jnp.where(counted == 0, 1, counted)) ** (1 / order)
    return data / jnp.where(divisor <= 0, 1, divisor)


@register_kernel("normalize", "jax")
def _normalize(processor, data, *, axis=None, window=None):
    """Return the data with each slice, or window, divided by its norm."""
    norm = processor.norm
    norms = ("l1", "l2", "max") + (("bit",) if window is None else ())
    if norm not in norms:
        msg = f"Norm value of {norm} is not supported. Supported values are {norms}"
        raise ValueError(msg)
    if window is not None:
        return _windowed_norm(data, axis, norm, window)
    data = _as_float(data)
    divisor = jnp.abs(data)
    if norm == "max":
        divisor = jnp.nanmax(divisor, axis=axis, keepdims=True)
    elif norm != "bit":
        order = int(norm[-1])
        total = jnp.nansum(divisor ** float(order), axis=axis, keepdims=True)
        divisor = total ** (1 / order)
    # Only zeros and NaN: left as they are.
    return data / jnp.where(divisor == 0, 1, divisor)


@register_kernel("standardize", "jax")
def _standardize(processor, data, *, axis=None):
    """Return the data less their mean over their deviation, NaN skipped."""
    data = _as_float(data)
    mean = jnp.nanmean(data, axis=axis, keepdims=True)
    return (data - mean) / jnp.nanstd(data, axis=axis, keepdims=True)


@register_kernel("radians_to_strain", "jax")
def _radians_to_strain(processor, data, *, const=None, factor=None):
    """Return phase scaled to strain; data without radians as they are."""
    return data if const is None else data * const * factor


# --- Derivatives and integrals


def _gradient(data, spacing, axis: int):
    """
    Return NumPy's `gradient`, second order at the ends too, along an axis:
    by a step, or where uneven by the coordinate's values.
    """
    data = jnp.moveaxis(data, axis, 0)
    if np.ndim(spacing) and np.shape(spacing)[0] < 2:
        # As NumPy fails, on the spacing of one value.
        raise IndexError("index 0 is out of bounds for axis 0 with size 0")
    if data.shape[0] < 3:
        msg = (
            "Shape of array too small to calculate a numerical gradient, "
            "at least (edge_order + 1) elements are required."
        )
        raise ValueError(msg)
    if np.ndim(spacing):
        steps = jnp.diff(_as_float(jnp.asarray(spacing)))
    else:
        steps = jnp.full(data.shape[0] - 1, spacing, np.float64)
    # NumPy takes values evenly spaced as a step: a central difference.
    even = (data[2:] - data[:-2]) / (2 * steps[0])
    one, two = (_along(x, 0, data.ndim) for x in (steps[:-1], steps[1:]))
    uneven = (
        -two / (one * (one + two)) * data[:-2]
        + (two - one) / (one * two) * data[1:-1]
        + one / (two * (one + two)) * data[2:]
    )
    inner = jnp.where(jnp.all(steps == steps[0]), even, uneven)
    one, two = steps[0], steps[1]
    first = (
        -(2 * one + two) / (one * (one + two)) * data[0]
        + (one + two) / (one * two) * data[1]
        - one / (two * (one + two)) * data[2]
    )
    one, two = steps[-2], steps[-1]
    last = (
        two / (one * (one + two)) * data[-3]
        - (two + one) / (one * two) * data[-2]
        + (2 * two + one) / (two * (one + two)) * data[-1]
    )
    out = jnp.concatenate([first[None], inner, last[None]])
    return jnp.moveaxis(out, 0, axis)


@register_kernel("differentiate", "jax")
@register_kernel("velocity_to_strain_rate", "jax")
def _differentiate(processor, data, *, axes=None, spacing=None, step=None):
    """Return the derivative along the axes, from samples `step` apart."""
    if processor.order != 2:
        # findiff's stencils: DASCore's NumPy kernel, which does not compile.
        warn_numpy_fallback(type(processor).name, "jax", skip_dascore=True)
        plan = {"axes": axes, "spacing": spacing, "step": step}
        return jnp.asarray(processor.numpy_kernel(np.asarray(data), **plan))
    dtype = processor.get_dtype(np.dtype(data.dtype))
    # Integers as float64; booleans fail to subtract, as in NumPy.
    data = data.astype(dtype) if _kind(data.dtype) in "iu" else data
    if step == 1:
        for axis, dx in zip(axes, spacing, strict=True):
            data = _gradient(data, dx, axis).astype(dtype)
        return data
    # One axis, by each subset of samples a step apart.
    (axis,), (dx,) = axes, spacing
    moved = jnp.moveaxis(data, axis, 0)
    out = jnp.zeros(moved.shape, dtype)
    for start in range(step):
        part = dx[start::step] if np.ndim(dx) else dx * step
        part = _gradient(moved[start::step], part, 0)
        out = out.at[start::step].set(part.astype(dtype))
    return jnp.moveaxis(out, 0, axis)


@register_kernel("velocity_to_strain_rate_edgeless", "jax")
def _edgeless(processor, data, *, ahead=None, behind=None, gauge_length=None):
    """Return the difference of samples a gauge apart, over the gauge length."""
    single = _single(data.dtype)
    # Single precision divides in double, as NumPy's.
    gauge = np.float64(gauge_length) if single else gauge_length
    # Integers divide to float64, as NumPy's, by an integer gauge too.
    out = _as_float(data[ahead] - data[behind]) / _operand(gauge)
    return out.astype(data.dtype) if single else out


def _integral(data, *, axes, spacing, definite: bool, skip_nan: bool):
    """
    Return trapezoids summed along the axes, or accumulated from zero.

    With `skip_nan`, a trapezoid which is NaN adds nothing, and NaN samples
    stay NaN.
    """
    for axis, dx in zip(axes, spacing, strict=True):
        size = data.shape[axis]
        if np.ndim(dx):
            dx = _along(jnp.diff(jnp.asarray(dx)), axis, data.ndim)
        upper, lower = (
            lax.slice_in_dim(data, x, x + size - 1, axis=axis) for x in (1, 0)
        )
        areas = (upper + lower) * (_operand(dx) / 2)
        if skip_nan:
            areas = jnp.where(jnp.isnan(areas), 0, areas)
        if definite:
            data = jnp.sum(areas, axis=axis, keepdims=True)
            continue
        zero = jnp.zeros_like(lax.slice_in_dim(data, 0, 1, axis=axis))
        total = jnp.cumsum(areas, axis=axis).astype(data.dtype)
        out = jnp.concatenate([zero, total], axis=axis)
        data = jnp.where(jnp.isnan(data), jnp.nan, out) if skip_nan else out
    return data


@register_kernel("integrate", "jax")
def _integrate(processor, data, *, axes=None, spacing=None):
    """Return the integral along the axes; any NaN skips NaN trapezoids everywhere."""
    if axes and _kind(data.dtype) in "biu":
        data = data.astype(np.float64)
    dtype = data.dtype
    if single := _single(dtype):
        # Summed in double, as NumPy's, then given back single.
        data = data.astype(np.promote_types(dtype, np.float64))
    integral = functools.partial(
        _integral, axes=axes, spacing=spacing, definite=processor.definite
    )
    skip, keep = (functools.partial(integral, skip_nan=x) for x in (True, False))
    out = lax.cond(jnp.any(jnp.isnan(data)), skip, keep, data)
    return out.astype(processor.get_dtype(dtype)) if single else out


# --- Analytic signal


def _analytic(data, axis: int, dtype):
    """Return the analytic signal along an axis, as scipy's `hilbert`, in `dtype`."""
    if _kind(data.dtype) == "c":
        raise ValueError("x must be real.")
    size, real = data.shape[axis], np.finfo(dtype).dtype
    # A real transform, as scipy's: positive frequencies doubled, negative zeroed.
    weights = np.full(size // 2 + 1, 2, real)
    weights[0] = 1
    if size % 2 == 0:
        weights[-1] = 1
    spectrum = jnp.fft.rfft(data.astype(real), axis=axis)
    spectrum = spectrum * _along(weights, axis, data.ndim)
    return jnp.fft.ifft(spectrum, n=size, axis=axis)


@register_kernel("hilbert", "jax")
def _hilbert(processor, data, *, axis=None):
    """Return the analytic signal along the axis."""
    return _analytic(data, axis, processor.get_dtype(np.dtype(data.dtype)))


@register_kernel("envelope", "jax")
def _envelope(processor, data, *, axis=None):
    """Return the magnitude of the analytic signal along the axis."""
    real = processor.get_dtype(np.dtype(data.dtype))
    return jnp.abs(_analytic(data, axis, np.result_type(real, np.complex64)))
