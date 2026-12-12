"""
PyTorch kernels for DASCore's operations.

Each is ``kernel(processor, data, **plan)`` with the keys of the plans DASCore
makes for the operation, each optional, and returns the dtype NumPy's kernel
would: torch's promotion differs, so dtypes are worked out with NumPy's
rules. None branches on the data, so each traces with `make_fx`.
"""

from __future__ import annotations

import functools
import operator

import numpy as np
import torch
from dascore.extensions import register_kernel
from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode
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


# --- Pass filter
#
# Each section runs in coupled form, whose state matrix is normal, as a scan:
# blocks of samples are matrix products, the states between them a log-depth
# scan. The direct form's matrix powers grow and cancel for narrow bands.

_BLOCK = 64


def _split(a):
    """Return float64 values as halves of their significands, summing exactly."""
    high = (a.view(torch.int64) & -(1 << 27)).view(torch.float64)
    return high, a - high


def _less_product(a, b, c):
    """Return ``a - b * c`` of float64 values, the product unrounded."""
    product = b * c
    (b_high, b_low), (c_high, c_low) = _split(b), _split(c)
    error = b_high * c_high - product + b_high * c_low + b_low * c_high + b_low * c_low
    return a - product - error


def _steady(sos):
    """Return each section's state for a unit step, as scipy's `sosfilt_zi`."""
    states, scale = [], 1.0
    for b0, b1, b2, _, a1, a2 in sos:
        gain = (b0 + b1 + b2) / (1 + a1 + a2)
        second = b2 - gain * a2
        states.append(scale * torch.stack([b1 - gain * a1 + second, second]))
        scale = scale * gain
    return torch.stack(states)


def _times(a, b, sign):
    """Return products of ``p + q j``, held as (p, q), where ``j * j = sign``."""
    (p, q), (r, s) = a.unbind(-1), b.unbind(-1)
    return torch.stack([p * r + sign * q * s, p * s + q * r], -1)


def _sections(sos) -> tuple:
    """
    Return the sections' poles' real parts and roots, and matrices, in
    double, for blocks of samples: a block's samples to outputs and to end
    states, and states to outputs and to the next block's.
    """
    b0, b1, b2, _, a1, a2 = sos.to(torch.float64).T
    # Poles -a1 / 2 +- root, root * root = discriminant / 4; the state
    # matrix [[p, q], [sign q, p]], held as (p, q), and its powers.
    discriminant = -_less_product(4 * a2, a1, a1)
    sign = torch.where(discriminant < 0, -1.0, 1.0)
    root = discriminant.abs().sqrt() / 2
    base = torch.stack([-a1 / 2, root], -1)
    powers = torch.stack([torch.ones_like(root), torch.zeros_like(root)], -1)[None]
    while len(powers) <= _BLOCK:
        powers = torch.cat([powers, _times(powers, base, sign)])
        base = _times(base, base, sign)
    p, q = powers[: _BLOCK + 1].unbind(-1)
    # The first state is the output less its direct term; narrow bands
    # cancel the products, kept unrounded.
    c1 = _less_product(b1, a1, b0)
    drive = _less_product(_less_product(b2, a2, b0), c1, a1 / 2) / root
    response = c1 * p + drive * q
    impulse = torch.cat([b0[None], response[: _BLOCK - 1]])
    lags = torch.arange(_BLOCK, device=sos.device)
    lags = (lags - lags[:, None])[..., None]
    ends = torch.stack([response, sign * c1 * q + drive * p], -1)[:_BLOCK].flip(0)
    return (
        torch.stack([-a1 / 2, root], -1),
        torch.where(lags < 0, 0, impulse[lags[..., 0].clamp(min=0)]).movedim(-1, 0),
        ends.transpose(0, 1),
        torch.stack([p, q])[:, :_BLOCK].movedim(-1, 0),
        torch.stack([p[-1], sign * q[-1], q[-1], p[-1]], -1).view(-1, 2, 2),
    )


def _eager(flag) -> bool:
    """Return a flag's value; traced, where it is unknown, False."""
    try:
        return bool(flag)
    except GuardOnDataDependentSymNode:
        return False


def _run(sections, x, states):
    """
    Return traces filtered along their last axis from each section's direct
    form states, (2, traces) in double. A non-finite sample makes all after
    it non-finite, as in scipy's recursion, and is filtered as zero.
    """
    traces, samples = x.shape
    count = -(-samples // _BLOCK)
    # A sum is finite only if every sample is.
    finite = _eager(x.sum().isfinite())
    if not finite:
        bad = ~x.isfinite()
        x = torch.where(bad, 0, x)
    padded = functional.pad(x, (0, count * _BLOCK - samples))
    blocks = padded.view(traces * count, _BLOCK)
    for (pole, impulse, ends, outputs, step), (z1, z2) in zip(
        zip(*sections, strict=True), states, strict=True
    ):
        # Each block's state at its end, from the section's in coupled form.
        start = torch.stack([z1, (z2 + pole[0] * z1) / pole[1]], -1).to(x.dtype)
        held = (blocks @ ends.to(x.dtype)).view(traces, count, 2)
        held = torch.cat([start[:, None], held], 1)
        shift = 1
        while shift <= count:
            later = held[:, shift:] + held[:, :-shift] @ step.to(x.dtype)
            held = torch.cat([held[:, :shift], later], 1)
            step, shift = step @ step, 2 * shift
        starts = held[:, :-1].reshape(traces * count, 2)
        blocks = (blocks @ impulse.to(x.dtype)).addmm_(starts, outputs.to(x.dtype))
    out = blocks.view(padded.shape)[:, :samples]
    if finite:
        return out
    first = bad.byte().argmax(-1, keepdim=True)
    first = torch.where(bad.any(-1, keepdim=True), first, samples)
    return torch.where(torch.arange(samples, device=x.device) >= first, torch.nan, out)


def _refuse(flags, msg: str):
    """Raise a ValueError if any flag is set, unless traced, where they are unknown."""
    if _eager(flags.any()):
        raise ValueError(msg)


def _refuse_short(samples: int, edge: int):
    """Raise as scipy does if there are no more samples than padding."""
    if samples <= edge:
        msg = (
            "The length of the input vector x must be greater than "
            f"padlen, which is {edge}."
        )
        raise ValueError(msg)


def _padding(sos, samples: int) -> tuple:
    """
    Return the width to pad in, and scipy's `sosfiltfilt` padding: three
    times the taps, one fewer per first-order section; traced, a tensor
    padded in the widest.
    """
    widest = 3 * (2 * sos.shape[0] + 1)
    first_order = torch.minimum((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum())
    edge = widest - 3 * first_order
    try:
        edge = int(edge)
    except GuardOnDataDependentSymNode:
        if samples <= widest:
            # A compiled run fails here, and runs eagerly where the padding is known.
            raise ValueError("Too few samples to pad while the sections are traced.")
        return widest, edge
    _refuse_short(samples, edge)
    return edge, edge


def _dtype(x, sos) -> torch.dtype:
    """Return the dtype scipy filters data in."""
    return _torch(np.result_type(_numpy(x.dtype), _numpy(sos.dtype)))


def _zero_phase(sos, x, width: int, edge):
    """
    Return traces filtered forward and back, as scipy's `sosfiltfilt`, with
    `edge` samples of odd extension; to `width`, its ends are repeated, which
    steady states pass through unchanged.
    """
    msg = "Filter not stable due to sum(a) == 0, i.e., having a pole at z = 1!"
    _refuse(1 + sos[:, 4] + sos[:, 5] == 0, msg)
    dtype, samples = _dtype(x, sos), x.shape[-1]
    index = torch.arange(samples + 2 * width, device=x.device)
    shift, end = width - edge, samples + width + edge - 1
    # Extended in the data's dtype, as scipy does; booleans doubled are integers.
    x = x.to(_torch(np.result_type(_numpy(x.dtype), 2)))
    left = 2 * x[:, :1] - x[:, 1 : width + 1].flip(-1)
    right = 2 * x[:, -1:] - x[:, -width - 1 : -1].flip(-1)
    extended = torch.cat([left, x, right], -1)[:, index.clamp(shift, end)].to(dtype)
    sections, steady = _sections(sos), _steady(sos).to(torch.float64)[..., None]
    forward = _run(sections, extended, steady * extended[:, 0].to(torch.float64))
    back = forward[:, end - (index - shift).clamp(min=0)]
    back = _run(sections, back, steady * back[:, 0].to(torch.float64))
    return back[:, width : width + samples].flip(-1)


def _forward(sos, x):
    """Return traces filtered from rest, as scipy's `sosfilt`."""
    x = x.to(_dtype(x, sos))
    rest = x.new_zeros(len(sos), 2, len(x), dtype=torch.float64)
    return _run(_sections(sos), x, rest)


def _rows(data, axis: int, function):
    """Return `function` of the data's traces along an axis; complex by parts."""
    moved = data.movedim(axis, -1)
    rows = moved.reshape(-1, moved.shape[-1])
    if rows.is_complex():
        parts = function(torch.cat([rows.real, rows.imag]))
        out = torch.complex(parts[: len(rows)], parts[len(rows) :])
    else:
        out = function(rows)
    return out.reshape(moved.shape).movedim(-1, axis)


@register_kernel("pass_filter", "pytorch")
def _pass_filter(processor, data, *, axis=None, sos=None):
    """Return the data filtered along the axis, once or forward and back."""
    sos = _tensor(sos, data.device)
    if processor.zerophase:
        width, edge = _padding(sos, data.shape[axis])
        function = functools.partial(_zero_phase, sos, width=width, edge=edge)
    else:
        function = functools.partial(_forward, sos)
    out = _rows(data, axis, function)
    return out.to(_torch(processor.get_dtype(_numpy(data.dtype))))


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
