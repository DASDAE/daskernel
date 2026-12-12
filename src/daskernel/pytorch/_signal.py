"""PyTorch kernels for DASCore's signal operations; see `_kernels`."""

from __future__ import annotations

import functools
import operator

import numpy as np
import torch
from dascore.extensions import register_kernel

from daskernel.pytorch._kernels import _along, _as_float, _numpy, _tensor, _torch, _with


def _single(dtype) -> bool:
    """Whether a dtype is single precision, real or complex."""
    return dtype in (torch.float32, torch.complex64)


# --- Rearranging


@register_kernel("flip", "pytorch")
def _flip(processor, data, *, axes=None):
    """Return the data mirrored along the axes; the data if there are none."""
    return torch.flip(data, axes) if axes else data


@register_kernel("roll", "pytorch")
def _roll(processor, data, *, axis=None, shift=None):
    """Return the data rolled along the axis."""
    return torch.roll(data, shift, axis)


# --- Scaling


def _nanmean(data, axis: int):
    """Return the mean of the non-NaN samples along an axis, kept."""
    valid = ~data.isnan()
    total = torch.where(valid, data, 0).sum(axis, keepdim=True)
    return total / valid.sum(axis, keepdim=True)


def _window(data, size: int, axis: int, reduce):
    """Return `reduce` over the window centred on each sample, ends reflected."""
    half, length = size // 2, data.shape[axis]
    head = data.narrow(axis, 0, half).flip(axis)
    tail = data.narrow(axis, length - half, half).flip(axis)
    padded = torch.cat([head, data, tail], axis)
    return reduce(padded.unfold(axis, size, 1), -1)


def _windowed_norm(data, axis: int, norm: str, window: int):
    """Return each sample divided by a norm of the window centred on it."""
    # Half precision widens, as scipy's filters do.
    data = _as_float(data)
    data = data.to(_torch(np.result_type(_numpy(data.dtype), np.float32)))
    if not data.shape[axis]:
        return data
    valid = data.isfinite()
    magnitude = torch.where(valid, data, 0).abs()
    if norm == "max":
        divisor = _window(magnitude, window, axis, torch.amax)
    else:
        order = int(norm[-1])
        # A mean of the finite samples: RMS or mean absolute value.
        summed = _window(magnitude ** float(order), window, axis, torch.sum)
        counted = _window(valid.to(summed.dtype), window, axis, torch.sum)
        divisor = (summed / torch.where(counted == 0, 1, counted)) ** (1 / order)
    return data / torch.where(divisor <= 0, 1, divisor)


@register_kernel("normalize", "pytorch")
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
    divisor = data.abs()
    if norm == "max":
        # A slice of only NaN divides by one: NaN, as by NumPy's NaN.
        divisor = torch.where(divisor.isnan(), 0, divisor).amax(axis, keepdim=True)
    elif norm != "bit":
        order = int(norm[-1])
        divisor = (divisor ** float(order)).nansum(axis, keepdim=True) ** (1 / order)
    # Only zeros and NaN: left as they are.
    return data / torch.where(divisor == 0, 1, divisor)


@register_kernel("standardize", "pytorch")
def _standardize(processor, data, *, axis=None):
    """Return the data less their mean over their deviation, NaN skipped."""
    data = _as_float(data)
    centred = data - _nanmean(data, axis)
    return centred / _nanmean(centred.abs() ** 2, axis).sqrt()


@register_kernel("radians_to_strain", "pytorch")
def _radians_to_strain(processor, data, *, const=None, factor=None):
    """Return phase scaled to strain; data without radians as they are."""
    if const is None:
        return data
    return _with(_with(data, const, operator.mul), factor, operator.mul)


# --- Derivatives and integrals


def _refuse_bool(data):
    """Raise the error NumPy raises subtracting booleans, not torch's."""
    if data.dtype == torch.bool:
        raise TypeError("numpy boolean subtract, the `-` operator, is not supported")


def _gradient(data, spacing, axis: int):
    """
    Return NumPy's `gradient`, second order at the ends too, along an axis:
    by a step, or where uneven by the coordinate's values.
    """
    data = data.movedim(axis, 0)
    if np.ndim(spacing) and np.shape(spacing)[0] < 2:
        # As NumPy fails, on the spacing of one value.
        raise IndexError("index 0 is out of bounds for axis 0 with size 0")
    if data.shape[0] < 3:
        msg = (
            "Shape of array too small to calculate a numerical gradient, "
            "at least (edge_order + 1) elements are required."
        )
        raise ValueError(msg)
    _refuse_bool(data)
    if np.ndim(spacing):
        steps = torch.diff(_as_float(_tensor(spacing, data.device)))
    else:
        size = (data.shape[0] - 1,)
        steps = torch.full(size, spacing, dtype=torch.float64, device=data.device)
    # Steps as one-element tensors, which torch, unlike 0-d ones, promotes
    # to double, as NumPy's float64 steps do.
    head, tail = steps[:2, None], steps[-2:, None]
    # NumPy takes values evenly spaced as a step: a central difference.
    even = (data[2:] - data[:-2]) / (2 * head[0])
    one, two = (_along(x, 0, data.ndim) for x in (steps[:-1], steps[1:]))
    uneven = (
        -two / (one * (one + two)) * data[:-2]
        + (two - one) / (one * two) * data[1:-1]
        + one / (two * (one + two)) * data[2:]
    )
    inner = torch.where((steps == steps[0]).all(), even, uneven)
    one, two = head
    first = (
        -(2 * one + two) / (one * (one + two)) * data[0]
        + (one + two) / (one * two) * data[1]
        - one / (two * (one + two)) * data[2]
    )
    one, two = tail
    last = (
        two / (one * (one + two)) * data[-3]
        - (two + one) / (one * two) * data[-2]
        + (2 * two + one) / (two * (one + two)) * data[-1]
    )
    return torch.cat([first[None], inner, last[None]]).movedim(0, axis)


def _second_order(processor) -> bool:
    """Whether a derivative is NumPy's `gradient`; findiff's orders are declined."""
    return processor.order == 2


@register_kernel("differentiate", "pytorch", accepts=_second_order)
@register_kernel("velocity_to_strain_rate", "pytorch", accepts=_second_order)
def _differentiate(processor, data, *, axes=None, spacing=None, step=None):
    """Return the derivative along the axes, from samples `step` apart."""
    dtype = _torch(processor.get_dtype(_numpy(data.dtype)))
    # Integers as float64; booleans fail to subtract, as in NumPy.
    data = data if data.dtype == torch.bool else data.to(dtype)
    if step == 1:
        for axis, dx in zip(axes, spacing, strict=True):
            data = _gradient(data, dx, axis).to(dtype)
        return data
    # One axis, by each subset of samples a step apart.
    (axis,), (dx,) = axes, spacing
    moved = data.movedim(axis, 0)
    out = torch.zeros(moved.shape, dtype=dtype, device=data.device)
    for start in range(step):
        part = dx[start::step] if np.ndim(dx) else dx * step
        out[start::step] = _gradient(moved[start::step], part, 0)
    return out.movedim(0, axis)


@register_kernel("velocity_to_strain_rate_edgeless", "pytorch")
def _edgeless(processor, data, *, ahead=None, behind=None, gauge_length=None):
    """Return the difference of samples a gauge apart, over the gauge length."""
    _refuse_bool(data)
    single = _single(data.dtype)
    # Single precision divides in double, as NumPy's.
    gauge = np.float64(gauge_length) if single else gauge_length
    # Integers divide to float64, as NumPy's, by an integer gauge too.
    out = _with(_as_float(data[ahead] - data[behind]), gauge, operator.truediv)
    return out.to(data.dtype) if single else out


def _integral(data, axes, spacing, definite: bool, skip_nan: bool):
    """
    Return trapezoids summed along the axes, or accumulated from zero.

    With `skip_nan`, a trapezoid which is NaN adds nothing, and NaN samples
    stay NaN.
    """
    for axis, dx in zip(axes, spacing, strict=True):
        size = data.shape[axis]
        pairs = data.narrow(axis, 1, size - 1) + data.narrow(axis, 0, size - 1)
        if np.ndim(dx):
            dx = _tensor(dx, data.device)
            areas = pairs * _along((dx[1:] - dx[:-1]) / 2, axis, data.ndim)
        else:
            areas = _with(pairs, dx / 2, operator.mul)
        if skip_nan:
            areas = torch.where(areas.isnan(), 0, areas)
        if definite:
            data = areas.sum(axis, keepdim=True)
            continue
        zero = torch.zeros_like(data.narrow(axis, 0, 1))
        out = torch.cat([zero, areas.cumsum(axis).to(data.dtype)], axis)
        data = torch.where(data.isnan(), torch.nan, out) if skip_nan else out
    return data


@register_kernel("integrate", "pytorch")
def _integrate(processor, data, *, axes=None, spacing=None):
    """Return the integral along the axes; any NaN skips NaN trapezoids everywhere."""
    data = _as_float(data) if axes else data
    dtype = data.dtype
    if single := _single(dtype):
        # Summed in double, as NumPy's, then given back single.
        data = data.to(torch.complex128 if dtype.is_complex else torch.float64)
    integral = functools.partial(_integral, data, axes, spacing, processor.definite)
    # Both, as `torch.where` picks: no branch on the data.
    out = torch.where(data.isnan().any(), integral(True), integral(False))
    return out.to(_torch(processor.get_dtype(_numpy(dtype)))) if single else out


# --- Analytic signal


def _analytic(data, axis: int, dtype):
    """Return the analytic signal along an axis, as scipy's `hilbert`, in `dtype`."""
    if data.is_complex():
        raise ValueError("x must be real.")
    size, real = data.shape[axis], np.finfo(dtype).dtype
    # A real transform, as scipy's: positive frequencies doubled, negative zeroed.
    weights = np.full(size // 2 + 1, 2, real)
    weights[0] = 1
    if size % 2 == 0:
        weights[-1] = 1
    spectrum = torch.fft.rfft(data.to(_torch(real)), dim=axis)
    spectrum = spectrum * _along(_tensor(weights, data.device), axis, data.ndim)
    return torch.fft.ifft(spectrum, n=size, dim=axis)


@register_kernel("hilbert", "pytorch")
def _hilbert(processor, data, *, axis=None):
    """Return the analytic signal along the axis."""
    return _analytic(data, axis, processor.get_dtype(_numpy(data.dtype)))


@register_kernel("envelope", "pytorch")
def _envelope(processor, data, *, axis=None):
    """Return the magnitude of the analytic signal along the axis."""
    real = processor.get_dtype(_numpy(data.dtype))
    return _analytic(data, axis, np.result_type(real, np.complex64)).abs()
