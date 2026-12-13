"""PyTorch kernel for experimental template matching; see `_kernels`."""

from __future__ import annotations

import torch
from dascore.extensions import register_kernel

from daskernel.experimental._template import _BLOCK, TemplateMatch, _scores
from daskernel.pytorch._kernels import _numpy, _tensor, _torch


def _median(values):
    """Return NumPy's median along the last axis: the mean of the middle two."""
    size = values.shape[-1]
    middle = values.sort(-1).values[..., (size - 1) // 2 : size // 2 + 1]
    return middle.mean(-1, keepdim=True)


@register_kernel(TemplateMatch, "pytorch")
def _template_match(
    processor, data, *, axis=None, energy=None, index=None, stack=None, template=None
):
    """Return each channel's coefficients, or their mean, by blocks of channels."""
    index, template, energy = (
        _tensor(x, data.device) for x in (index, template, energy)
    )
    count, length = len(index), data.shape[axis]
    lags = length - template.shape[-1] + 1
    out = data.new_zeros((1 if stack else count, lags), dtype=torch.float64)
    # Blocks of channels, as the reference's; never traced, see `_unrolled`.
    step = max(1, _BLOCK // length)
    for start in range(0, count, step):
        rows = slice(start, start + step)
        values = data.index_select(1 - axis, index[rows]).movedim(1 - axis, 0)
        values = values.to(torch.float64)
        scores = _scores(
            torch, torch.fft, _median, values, template[rows], energy[rows]
        )
        if stack:
            out += scores.sum(0) / count
        else:
            out[rows] = scores
    dtype = _torch(processor.get_dtype(_numpy(data.dtype)))
    return out.movedim(-1, axis).to(dtype)
