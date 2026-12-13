"""PyTorch kernels for the experimental coherence measures; see `_kernels`."""

from __future__ import annotations

import numpy as np
import torch
from dascore.extensions import register_kernel
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from torch.nn import functional

from daskernel.experimental._coherence import (
    LocalSimilarity,
    LocalSlowness,
    Semblance,
    _add_shifted,
)
from daskernel.experimental._template import TemplateMatch
from daskernel.pytorch._kernels import _numpy, _tensor, _torch
from daskernel.pytorch._spectral import _CHUNK, _mapped


def _window_sum(data, size: int):
    """Return sums of centred windows of odd `size` along the last axis."""
    half = size // 2
    padded = functional.pad(data, (half, half))
    if get_proxy_mode():
        # Shifted copies, which inductor fuses; it sums unfolded windows slowly.
        return sum(padded[..., k : k + data.shape[-1]] for k in range(size))
    return padded.unfold(-1, size, 1).sum(-1)


def _divide(top, bottom):
    """Return top / bottom, 0 where both are 0."""
    return top / torch.where(bottom == 0, 1, bottom)


def _work(processor, data, axes):
    """Return the data as the reference works them, distance first, time last."""
    dtype = _numpy(data.dtype)
    dtype = np.result_type(dtype, processor.get_dtype(dtype))
    return data.movedim(axes, (0, -1)).to(_torch(dtype))


def _unrolled(step) -> bool:
    """Whether a step's loops unroll, traced, into sums inductor holds at once."""
    if isinstance(step.processor, (LocalSlowness, TemplateMatch)):
        return True
    if not isinstance(step.processor, LocalSimilarity):
        return False
    return bool(step.plan["lags"] or step.plan["neighbors"] > 1)


@register_kernel(LocalSimilarity, "pytorch")
def _local_similarity(
    processor, data, *, axes=None, lags=None, neighbors=None, window=None
):
    """Return each channel's mean, over neighbours, of its best |CC|."""
    x = _work(processor, data, axes)
    count, size = x.shape[0], x.shape[-1]
    padded = functional.pad(x, (lags, lags))
    power = padded.abs() ** 2
    # Where a neighbour, at each lag, is within the data.
    live = _tensor(np.pad(np.ones(size, _numpy(power.dtype)), lags), x.device)
    total = torch.zeros_like(power[..., :size])
    near = min(neighbors, count - 1)
    for k in (*range(-near, 0), *range(1, near + 1)):
        # Channels i, and their neighbours i + k.
        i = slice(max(-k, 0), count - max(k, 0))
        j = slice(max(k, 0), count - max(-k, 0))
        best = None
        for lag in range(2 * lags + 1):
            # Each norm sums only the samples the product reads.
            at = slice(lag, lag + size)
            mine = _window_sum(power[i, ..., lags : lags + size] * live[at], window)
            theirs = _window_sum(power[j, ..., at], window)
            cross = _window_sum(x[i] * padded[j, ..., at].conj(), window).abs()
            ratio = _divide(cross, mine.sqrt() * theirs.sqrt())
            best = ratio if best is None else torch.maximum(best, ratio)
        total[i] += best
    channel = np.arange(count)
    have = np.minimum(channel, near) + np.minimum(count - 1 - channel, near)
    have = _tensor(have.astype(_numpy(power.dtype)), x.device)
    total = total / have.reshape(-1, *[1] * (x.ndim - 1))
    out = _torch(processor.get_dtype(_numpy(data.dtype)))
    return total.movedim((0, -1), axes).to(out)


@register_kernel(Semblance, "pytorch")
def _semblance(processor, data, *, axes=None, shifts=None, window=None):
    """Return the semblance of each row of shifts, in chunks of rows."""
    x = _work(processor, data, axes)
    real = _torch(np.finfo(_numpy(x.dtype)).dtype)
    # Real and imaginary parts second: inductor fuses real gathers, not complex.
    x = torch.view_as_real(x).movedim(-1, 1) if x.is_complex() else x[:, None]
    count, size, per = x.shape[0], x.shape[-1], max(1, x[0].numel())
    time = torch.arange(size, device=x.device)
    # Traced, all channels, which inductor fuses; eagerly, blocks of them.
    block = count if get_proxy_mode() else min(count, max(1, _CHUNK // per))

    def scan(rows):
        """Return the semblance of rows of shifts, summed by blocks of channels."""
        stack = power = live = 0
        for start in range(0, count, block):
            y, row = x[start : start + block], rows[:, start : start + block]
            shape = (-1, len(y), *[1] * (x.ndim - 2), size)
            # A whole shift reads one sample, not its neighbour too.
            whole = row.floor()
            frac = (row - whole).to(real).reshape(*shape[:-1], 1)
            first = time + whole.to(torch.int64)[..., None]
            last = first + (row - whole).ceil().to(torch.int64)[..., None]
            inside = ((first >= 0) & (last < size)).reshape(shape)
            a, b = (
                torch.take_along_dim(y[None], z.clamp(0, size - 1).reshape(shape), -1)
                for z in (first, last)
            )
            traces = torch.where(inside, a + frac * (b - a), 0)
            stack = stack + traces.sum(1)
            power = power + (traces**2).sum(1)
            live = live + inside.sum(1)
        top = _window_sum((stack**2).sum(1), window)
        return _divide(top, _window_sum(live[:, 0].to(real) * power.sum(1), window))

    out = _mapped(scan, _tensor(shifts, x.device), block * per)
    dtype = _torch(processor.get_dtype(_numpy(data.dtype)))
    return out.movedim((0, -1), axes).to(dtype)


@register_kernel(LocalSlowness, "pytorch")
def _local_slowness(
    processor,
    data,
    *,
    axes=None,
    semblance=None,
    shifts=None,
    slowness=None,
    window=None,
):
    """Return each sample's slowness of greatest semblance, or that semblance."""
    x = _work(processor, data, axes)
    real = _torch(np.finfo(_numpy(x.dtype)).dtype)
    count, near = len(x), len(shifts[0]) // 2
    best = x.new_full(x.shape, -torch.inf, dtype=real)
    found = torch.zeros_like(best)
    # As the reference's: semblances alike but for roundoff differ by less.
    tolerance = 8 * (len(shifts[0]) + window) * torch.finfo(real).eps
    block = max(1, _CHUNK // max(1, x[0].numel()))
    for start in range(0, count, block):
        stop = min(start + block, count)
        rows, shape = slice(start, stop), x[start:stop].shape
        # Shifts read on the host, as never traced; see `_unrolled`.
        for value, row in zip(slowness, shifts):
            stack, power = x.new_zeros(shape), x.new_zeros(shape, dtype=real)
            live = x.new_zeros((shape[0], *[1] * (x.ndim - 2), shape[-1]), dtype=real)
            for k, shift in zip(range(-near, near + 1), row):
                # The block's channels i with a neighbour i + k.
                first = max(start, -k)
                last = max(first, min(stop, count - k))
                i = slice(first - start, last - start)
                sums = (stack[i], power[i], live[i])
                _add_shifted(sums, x[first + k : last + k], shift)
            top = _window_sum(stack.abs() ** 2, window)
            now = _divide(top, _window_sum(live * power, window))
            better = now > best[rows] + tolerance
            found[rows] = torch.where(better, float(value), found[rows])
            best[rows] = torch.where(better | now.isnan(), now, best[rows])
    out = best if semblance else found.masked_fill_(best.isnan(), torch.nan)
    dtype = _torch(processor.get_dtype(_numpy(data.dtype)))
    return out.movedim((0, -1), axes).to(dtype)
