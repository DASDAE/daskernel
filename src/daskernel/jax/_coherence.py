"""JAX kernels for the experimental coherence measures; see `_kernels`."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from dascore.extensions import register_kernel
from jax import lax

from daskernel.experimental._coherence import LocalSimilarity, Semblance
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
