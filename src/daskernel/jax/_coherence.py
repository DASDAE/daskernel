"""JAX kernels for the experimental coherence measures; see `_kernels`."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from dascore.extensions import register_kernel
from jax import lax

from daskernel.experimental._coherence import LocalSimilarity, Semblance


def _window_sum(data, size: int):
    """Return sums of centred windows of odd `size` along the last axis."""
    pad = [(0, 0)] * (data.ndim - 1) + [(size // 2, size // 2)]
    dims = (1,) * (data.ndim - 1) + (size,)
    zero = np.zeros((), data.dtype)
    return lax.reduce_window(data, zero, lax.add, dims, (1,) * data.ndim, pad)


def _divide(top, bottom):
    """Return top / bottom, 0 where both are 0."""
    return top / jnp.where(bottom == 0, 1, bottom)


def _work(processor, data, axes):
    """Return the data as the reference works them, distance first, time last."""
    dtype = np.dtype(data.dtype)
    dtype = np.result_type(dtype, processor.get_dtype(dtype))
    return jnp.moveaxis(data, axes, (0, -1)).astype(dtype)


@register_kernel(LocalSimilarity, "jax")
def _local_similarity(
    processor, data, *, axes=None, lags=None, neighbors=None, window=None
):
    """Return each channel's mean, over neighbours, of its best |CC|."""
    x = _work(processor, data, axes)
    count, size = x.shape[0], x.shape[-1]
    padded = jnp.pad(x, [(0, 0)] * (x.ndim - 1) + [(lags, lags)])
    power = jnp.abs(padded) ** 2
    # Where a neighbour, at each lag, is within the data.
    live = np.pad(np.ones(size, power.dtype), lags)
    near = min(neighbors, count - 1)
    # Channels i, and their neighbours i + k.
    pairs = [
        (slice(max(-k, 0), count - max(k, 0)), slice(max(k, 0), count - max(-k, 0)))
        for k in (*range(-near, 0), *range(1, near + 1))
    ]

    def lag(best, start):
        """Return the best ratios, with one more lag's."""

        def at(z):
            """Return the samples at this lag."""
            return lax.dynamic_slice_in_dim(z, start, size, axis=-1)

        # Each norm sums only the samples the product reads.
        mine = jnp.sqrt(_window_sum(power[..., lags : lags + size] * at(live), window))
        theirs = jnp.sqrt(_window_sum(at(power), window))
        out = []
        for (i, j), value in zip(pairs, best, strict=True):
            cross = jnp.abs(_window_sum(x[i] * jnp.conj(at(padded[j])), window))
            out.append(jnp.maximum(value, _divide(cross, mine[i] * theirs[j])))
        return out, None

    total = jnp.zeros(power[..., :size].shape, power.dtype)
    # Scanned, one lag's sums are held at a time; unrolled, XLA holds them all.
    best, _ = lax.scan(lag, [total[i] for i, _ in pairs], jnp.arange(2 * lags + 1))
    for (i, _), value in zip(pairs, best, strict=True):
        total = total.at[i].add(value)
    channel = np.arange(count)
    have = np.minimum(channel, near) + np.minimum(count - 1 - channel, near)
    total = total / have.reshape(-1, *[1] * (x.ndim - 1)).astype(power.dtype)
    out = processor.get_dtype(np.dtype(data.dtype))
    return jnp.moveaxis(total, (0, -1), axes).astype(out)


@register_kernel(Semblance, "jax")
def _semblance(processor, data, *, axes=None, shifts=None, window=None):
    """Return the semblance of each row of shifts, a row at a time."""
    x = _work(processor, data, axes)
    real = np.finfo(x.dtype).dtype
    size = x.shape[-1]
    shape = (-1, *[1] * (x.ndim - 2), size)

    def scan(row):
        """Return the semblance of one row of shifts."""
        # A whole shift reads one sample, not its neighbour too.
        whole = jnp.floor(row)
        frac = (row - whole).astype(real).reshape(*shape[:-1], 1)
        first = jnp.arange(size) + whole.astype(np.int64)[:, None]
        last = first + jnp.ceil(row - whole).astype(np.int64)[:, None]
        inside = ((first >= 0) & (last < size)).reshape(shape)
        a, b = (
            jnp.take_along_axis(x, jnp.clip(z, 0, size - 1).reshape(shape), -1)
            for z in (first, last)
        )
        traces = jnp.where(inside, a + frac * (b - a), 0)
        stack, live = traces.sum(axis=0), inside.sum(axis=0).astype(real)
        power = (jnp.abs(traces) ** 2).sum(axis=0)
        top = _window_sum(jnp.abs(stack) ** 2, window)
        return _divide(top, _window_sum(live * power, window))

    out = lax.map(scan, jnp.asarray(shifts))
    dtype = processor.get_dtype(np.dtype(data.dtype))
    return jnp.moveaxis(out, (0, -1), axes).astype(dtype)
