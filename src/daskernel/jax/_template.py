"""JAX kernel for experimental template matching; see `_kernels`."""

from __future__ import annotations

import functools

import jax.numpy as jnp
import numpy as np
from dascore.extensions import register_kernel
from jax import lax

from daskernel.experimental._template import _BLOCK, TemplateMatch, _scores

_median = functools.partial(jnp.median, axis=-1, keepdims=True)


@register_kernel(TemplateMatch, "jax")
def _template_match(
    processor, data, *, axis=None, energy=None, index=None, stack=None, template=None
):
    """Return each channel's coefficients, or their mean, by blocks of channels."""
    count, length = len(index), data.shape[axis]
    lags = length - template.shape[-1] + 1
    # Blocks of channels, as the reference's; the last overlaps the one before.
    block = min(count, max(1, _BLOCK // length))
    firsts = np.arange(0, count, max(block, 1))
    arrays = [jnp.asarray(x) for x in (index, template, energy)]

    def scan(out, item):
        """Return the output with a block of channels', from `start`."""
        start, first = item
        rows, template, energy = (
            lax.dynamic_slice_in_dim(x, start, block) for x in arrays
        )
        values = jnp.moveaxis(jnp.take(data, rows, axis=1 - axis), 1 - axis, 0)
        values = values.astype(np.float64)
        scores = _scores(jnp, jnp.fft, _median, values, template, energy)
        if not stack:
            return lax.dynamic_update_slice_in_dim(out, scores, start, 0), None
        # Channels the block before held are not summed again.
        new = (start + jnp.arange(block) >= first)[:, None]
        return out + jnp.where(new, scores, 0).sum(axis=0) / count, None

    starts = np.minimum(firsts, count - block)
    out = jnp.zeros((1 if stack else count, lags), np.float64)
    out, _ = lax.scan(scan, out, (starts, firsts))
    dtype = processor.get_dtype(np.dtype(data.dtype))
    return jnp.moveaxis(out, -1, axis).astype(dtype)
