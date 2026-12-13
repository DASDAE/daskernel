"""PyTorch kernels for the experimental coherence measures; see `_kernels`."""

from __future__ import annotations

import numpy as np
import torch
from dascore.extensions import register_kernel
from torch.fx.experimental.proxy_tensor import get_proxy_mode
from torch.nn import functional

from daskernel.experimental._coherence import LocalSimilarity, Semblance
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
    near = min(neighbors, count - 1)
    # Channels i, and their neighbours i + k.
    pairs = [
        (slice(max(-k, 0), count - max(k, 0)), slice(max(k, 0), count - max(-k, 0)))
        for k in (*range(-near, 0), *range(1, near + 1))
    ]
    best = [None] * len(pairs)
    for lag in range(2 * lags + 1):
        at = slice(lag, lag + size)
        # Each norm sums only the samples the product reads.
        mine = _window_sum(power[..., lags : lags + size] * live[at], window).sqrt()
        theirs = _window_sum(power[..., at], window).sqrt()
        for number, (i, j) in enumerate(pairs):
            cross = _window_sum(x[i] * padded[j, ..., at].conj(), window).abs()
            ratio = _divide(cross, mine[i] * theirs[j])
            best[number] = torch.maximum(best[number], ratio) if lag else ratio
    total = torch.zeros_like(power[..., :size])
    for (i, _), value in zip(pairs, best, strict=True):
        total[i] += value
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
    count, size = x.shape[0], x.shape[-1]
    time = torch.arange(size, device=x.device)
    # Traced, all channels, which inductor fuses; eagerly, blocks of them.
    block = max(1, _CHUNK // x[0].numel())
    block = count if get_proxy_mode() else min(block, count)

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
            power = power + (traces.abs() ** 2).sum(1)
            live = live + inside.sum(1)
        top = _window_sum(stack.abs() ** 2, window)
        return _divide(top, _window_sum(live.to(real) * power, window))

    out = _mapped(scan, _tensor(shifts, x.device), block * x[0].numel())
    dtype = _torch(processor.get_dtype(_numpy(data.dtype)))
    return out.movedim((0, -1), axes).to(dtype)
