"""Experimental multichannel template matching."""

from __future__ import annotations

from typing import Any

import dascore as dc
import numpy as np
import scipy.fft as sft
from dascore.exceptions import ParameterError

# The most samples a block of channels holds, unless one channel holds more.
_BLOCK = 2**16


def _like(coord, like):
    """Return a coordinate in another's units, where both have units."""
    both = coord.units is not None and like.units is not None
    return coord.convert_units(like.units) if both else coord


def _channels(coord, template) -> np.ndarray:
    """Return the index of the data's distance nearest each of the template's."""
    values, wanted = coord.values, _like(template, coord).values
    order = np.argsort(values)
    found = np.searchsorted(values, wanted, sorter=order)
    near = order[np.clip([found - 1, found], 0, len(values) - 1)]
    nearest = np.abs(values[near] - wanted).argmin(axis=0)
    index = np.take_along_axis(near, nearest[None], axis=0)[0]
    if not np.isclose(values[index], wanted, 1e-9, 0).all():
        msg = "template_match's template channels must be among the data's."
        raise ParameterError(msg)
    return index


def _windows(values, size: int):
    """
    Return the sums of each `size` samples along the last axis, and of the
    two blocks of `size` they lie in: cumulative sums restart every block,
    so their rounding stays near.
    """
    rows, length = values.shape
    blocks = (length - size) // size + 2
    padded = np.pad(values, [(0, 0), (0, blocks * size - length)])
    sums = np.cumsum(padded.reshape(rows, blocks, size), axis=-1)
    total = sums[..., -1:]
    before = np.concatenate([np.zeros_like(total), sums[..., :-1]], axis=-1)
    windows = total[:, :-1] - before[:, :-1] + before[:, 1:]
    pairs = np.broadcast_to(total[:, :-1] + total[:, 1:], windows.shape)
    lags = length - size + 1
    return windows.reshape(rows, -1)[:, :lags], pairs.reshape(rows, -1)[:, :lags]


def _energy(xp, sums, squares, scale, size: int):
    """Return windows' energy about their mean; 0 below rounding of `scale`."""
    energy = squares - sums * sums / size
    return xp.where(energy <= size * xp.finfo(energy.dtype).eps * scale, 0, energy)


def _ratio(xp, top, bottom):
    """Return top / bottom, 0 where bottom is 0."""
    return xp.where(bottom == 0, 0, top / xp.where(bottom == 0, 1, bottom))


class TemplateMatch(dc.PatchProcessor):
    r"""
    Match a multichannel template: each channel's normalized cross-correlation.

    At each lag, the Pearson coefficient of each template channel with the
    data it overlays, then their mean (Gibbons & Ringdal 2006,
    doi:10.1111/j.1365-246X.2006.02865.x; for DAS, Li & Zhan 2018,
    doi:10.1093/gji/ggy359). In [-1, 1]; 0 where the window or template is
    flat, NaN where the window holds NaN. Times are where the template
    starts, at lags where it fits.

    Parameters
    ----------
    template
        A (distance, time) patch with the data's time step, on some of
        its channels.
    stack
        If True, the channels' mean, as `patch.mean("distance")` gives it.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>> template = patch.select(time=(100, 150), samples=True)
    >>> cc = patch.experimental.template_match(template)
    >>> assert abs(float(cc.data.max()) - 1) < 1e-9
    """

    __version__ = "0.1"
    template: Any
    stack: bool = True
    required_dims = ("distance", "time")
    data_type = "correlation"

    @staticmethod
    def template_match(patch, /, template: Any, stack: bool = True):
        """Match a multichannel template."""
        return TemplateMatch(template=template, stack=stack).run(patch)

    def get_dtype(self, dtype):
        """Keep single precision; the rest become float64."""
        return np.dtype(np.float32 if dtype.char == "f" else np.float64)

    def get_metadata(self, meta):
        """Return the scores' metadata, and the template, demeaned, by channel."""
        template = self.template
        if not isinstance(template, dc.Patch):
            raise ParameterError("template_match's template must be a Patch.")
        if meta.ndim != 2 or set(template.dims) != set(meta.dims):
            msg = "template_match needs data and template of dims (distance, time)."
            raise ParameterError(msg)
        if any(np.dtype(x.dtype).kind == "c" for x in (meta, template)):
            raise ParameterError("template_match needs real data and template.")
        time = meta.get_coord("time", require_evenly_sampled=True)
        size = len(template.get_coord("time"))
        step = _like(template.get_coord("time", require_evenly_sampled=True), time)
        if not np.isclose(dc.to_float(step.step), dc.to_float(time.step), 1e-9, 0):
            msg = f"template_match's template step {step.step} is not {time.step}."
            raise ParameterError(msg)
        if size > len(time):
            raise ParameterError("template_match's template is longer than the data.")
        index = _channels(meta.get_coord("distance"), template.get_coord("distance"))
        lags = slice(0, len(time) - size + 1)
        coords, _ = meta.coords.isel(distance=index, time=lags)
        if self.stack:
            coord = coords.get_coord("distance").reduce_coord(dim_reduce="empty")
            coords = coords.drop_associated("distance", None).update(distance=coord)
        out = meta.new(coords=coords, attrs=meta.attrs.update(data_units=None))
        # Median first, so a flat channel is exactly zero.
        values = np.asarray(template.data, np.float64)
        values = np.moveaxis(values, template.get_axis("time"), -1)
        values = values - np.median(values, axis=-1, keepdims=True)
        values = values - values.mean(axis=-1, keepdims=True)
        plan = {
            "axis": meta.get_axis("time"),
            "index": index,
            "template": values,
            "energy": (values * values).sum(axis=-1, keepdims=True),
            "stack": self.stack,
        }
        return out, plan

    def numpy_kernel(self, data, *, axis, index, template, energy, stack):
        """Return each channel's coefficients, or their mean."""
        dtype = self.get_dtype(data.dtype)
        data = np.moveaxis(data, axis, -1)
        size, length = template.shape[-1], data.shape[-1]
        lags, fft = length - size + 1, sft.next_fast_len(length, real=True)
        out = np.zeros((1 if stack else len(index), lags))
        step = max(1, _BLOCK // length)
        for start in range(0, len(index), step):
            rows = slice(start, start + step)
            # In float64, 0 for NaN, less the median, as for the template.
            values = data[index[rows]].astype(np.float64)
            finite = np.isfinite(values)
            values = np.where(finite, values, 0)
            values -= np.median(values, axis=-1, keepdims=True)
            shape = sft.rfft(template[rows], fft).conj()
            top = sft.irfft(sft.rfft(values, fft) * shape, fft)[:, :lags]
            (sums, _), (squares, scale), (bad, _) = (
                _windows(x, size) for x in (values, values * values, ~finite)
            )
            windows = _energy(np, sums, squares, scale, size)
            scores = _ratio(np, top, np.sqrt(energy[rows]) * np.sqrt(windows))
            # NaN where the window holds NaN or infinity, as rolling ops give.
            scores = np.where(bad > 0, np.nan, scores)
            if stack:
                out += scores.sum(axis=0) / len(index)
            else:
                out[rows] = scores
        return np.moveaxis(out, -1, axis).astype(dtype, copy=False)
