"""JAX kernels for the experimental coherence measures; see `_kernels`."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from dascore.extensions import register_kernel
from jax import lax

from daskernel.experimental._coherence import (
    _BLOCK,
    LocalSimilarity,
    LocalSlowness,
    Semblance,
)
from daskernel.jax._kernels import _along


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
    own = power[..., lags : lags + size]
    # Where a neighbour, at each lag, is within the data.
    live = np.pad(np.ones(size, power.dtype), lags)
    channel = np.arange(count)
    near = min(neighbors, count - 1)

    def neighbour(total, k):
        """Return the total with each channel's best ratio with channel + k."""
        # Scanned, as the lags, so one neighbour's sums are held at a time.
        j = jnp.clip(channel + k, 0, count - 1)
        other, other_power = padded[j], power[j]

        def lag(best, start):
            """Return the best ratios, with one more lag's."""

            def at(z):
                """Return the samples at this lag."""
                return lax.dynamic_slice_in_dim(z, start, size, axis=-1)

            # Each norm sums only the samples the product reads.
            mine = _window_sum(own * at(live), window)
            theirs = _window_sum(at(other_power), window)
            cross = jnp.abs(_window_sum(x * jnp.conj(at(other)), window))
            ratio = _divide(cross, jnp.sqrt(mine) * jnp.sqrt(theirs))
            return jnp.maximum(best, ratio), None

        best, _ = lax.scan(lag, jnp.zeros_like(own), jnp.arange(2 * lags + 1))
        has = (channel + k >= 0) & (channel + k < count)
        return total + jnp.where(_along(has, 0, x.ndim), best, 0), None

    offsets = np.array([*range(-near, 0), *range(1, near + 1)])
    total, _ = lax.scan(neighbour, jnp.zeros_like(own), offsets)
    have = np.minimum(channel, near) + np.minimum(count - 1 - channel, near)
    total = total / _along(have.astype(power.dtype), 0, x.ndim)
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


@register_kernel(LocalSlowness, "jax")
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
    real = np.finfo(x.dtype).dtype
    count, size, near = x.shape[0], x.shape[-1], shifts.shape[1] // 2
    # As the reference's: semblances alike but for roundoff differ by less.
    tolerance = 8 * (shifts.shape[1] + window) * np.finfo(real).eps
    # Blocks of channels, as the reference's; the last overlaps the one before.
    block = min(count, max(1, _BLOCK // max(1, x[0].size)))
    shape, time = (block, *x.shape[1:]), jnp.arange(size)
    rows = (jnp.asarray(slowness).astype(real), jnp.asarray(shifts))

    def channels(out, start):
        """Return the output with the block of channels from `start`."""
        channel = start + jnp.arange(block)

        def neighbour(sums, item):
            """Return the sums with each channel's neighbour k, read `shift` later."""
            k, shift = item
            # A whole shift reads one sample, not its neighbour too.
            whole = jnp.floor(shift)
            first = time + whole.astype(np.int64)
            last = first + jnp.ceil(shift - whole).astype(np.int64)
            has = _along((channel + k >= 0) & (channel + k < count), 0, x.ndim)
            inside = has & (first >= 0) & (last < size)
            y = x[jnp.clip(channel + k, 0, count - 1)]
            a, b = (
                jnp.take(y, jnp.clip(z, 0, size - 1), axis=-1) for z in (first, last)
            )
            trace = jnp.where(inside, a + (shift - whole).astype(real) * (b - a), 0)
            stack, power, live = sums
            return (stack + trace, power + jnp.abs(trace) ** 2, live + inside), None

        def scan(carry, item):
            """Return the best semblances and their slownesses, with one more."""
            best, found = carry
            value, row = item
            live = jnp.zeros((block, *[1] * (x.ndim - 2), size), real)
            sums = (jnp.zeros(shape, x.dtype), jnp.zeros(shape, real), live)
            offsets = np.arange(-near, near + 1)
            (stack, power, live), _ = lax.scan(neighbour, sums, (offsets, row))
            top = _window_sum(jnp.abs(stack) ** 2, window)
            now = _divide(top, _window_sum(live * power, window))
            better = now > best + tolerance
            best = jnp.where(better | jnp.isnan(now), now, best)
            return (best, jnp.where(better, value, found)), None

        empty = (jnp.full(shape, -np.inf, real), jnp.zeros(shape, real))
        (best, found), _ = lax.scan(scan, empty, rows)
        done = best if semblance else jnp.where(jnp.isnan(best), np.nan, found)
        return lax.dynamic_update_slice_in_dim(out, done, start, 0), None

    starts = np.minimum(np.arange(0, count, block), count - block)
    out, _ = lax.scan(channels, jnp.zeros(x.shape, real), starts)
    dtype = processor.get_dtype(np.dtype(data.dtype))
    return jnp.moveaxis(out, (0, -1), axes).astype(dtype)
