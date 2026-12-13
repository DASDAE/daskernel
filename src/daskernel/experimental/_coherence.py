"""Experimental measures of coherence across channels, in time windows."""

from __future__ import annotations

from typing import Any

import dascore as dc
import numpy as np
from dascore.exceptions import ParameterError
from dascore.units import convert_units
from dascore.utils.window import resolve_window
from scipy.ndimage import correlate1d


def _samples(meta, value, samples: bool, odd: bool = True) -> int:
    """Return a length along time in samples, odd for a centred window."""
    window = resolve_window(
        meta,
        {"time": value},
        samples=samples,
        allow_multiple=False,
        require_odd=odd,
        min_samples=int(odd),
        enforce_lt_coord=True,
    )
    return window.size[0]


def _window_sum(data, size: int):
    """Return sums of centred windows of odd `size` along the last axis."""
    return correlate1d(data, np.ones(size), axis=-1, mode="constant")


def _divide(top, bottom):
    """Return top / bottom, 0 where both are 0."""
    return top / np.where(bottom == 0, 1, bottom)


class _Coherence(dc.PatchProcessor):
    """Run on (distance, ..., time) data, giving real floats."""

    name = None
    data_type = ""
    required_dims = ("distance", "time")

    def get_dtype(self, dtype):
        """Keep single precision, made real; the rest become float64."""
        return np.dtype(np.float32 if dtype.char in "fF" else np.float64)

    def _metadata(self, meta, coords=None):
        """Return the metadata with no data units, and the axes."""
        out = meta.new(coords=coords, attrs=meta.attrs.update(data_units=None))
        return out, {"axes": (meta.get_axis("distance"), meta.get_axis("time"))}

    def _work(self, data, axes):
        """Return the data as floats, distance first and time last."""
        dtype = np.result_type(data.dtype, self.get_dtype(data.dtype))
        return np.moveaxis(data, axes, (0, -1)).astype(dtype, copy=False)

    def _done(self, result, axes, dtype):
        """Return a result back in the data's axes, in the result's dtype."""
        out = np.moveaxis(result, (0, -1), axes)
        return out.astype(self.get_dtype(dtype), copy=False)


class LocalSimilarity(_Coherence):
    r"""
    Mean windowed similarity of each channel with its neighbours.

    The mean, over `neighbors` channels each side (fewer at the ends), of the
    largest $|\sum u_i(t + m) u_j^*(t + m + l)| / \sqrt{\sum |u_i|^2
    \sum |u_j|^2}$ over lags $|l| \le$ `max_lag`, summed over a window
    centred on $t$ (Li et al. 2018, doi:10.1038/s41598-018-19728-w). In
    [0, 1]. Windows are cut at the ends of the data.

    Parameters
    ----------
    window
        The window; a quantity, or a number in time units or samples. Odd in
        samples; rounded up to odd otherwise.
    neighbors
        Channels each side compared.
    max_lag
        The largest lag searched, as `window` is given.
    samples
        If True, numbers are samples.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>> similarity = patch.experimental.local_similarity(0.05, max_lag=0.01)
    """

    __version__ = "0.1"
    window: Any
    neighbors: int = 1
    max_lag: Any = 0
    samples: bool = False

    @staticmethod
    def local_similarity(
        patch, /, window: Any, neighbors: int = 1, max_lag: Any = 0, samples=False
    ):
        """Mean windowed similarity of each channel with its neighbours."""
        return LocalSimilarity(
            window=window, neighbors=neighbors, max_lag=max_lag, samples=samples
        ).run(patch)

    def get_metadata(self, meta):
        """Return the metadata, without units, and the window and lags."""
        if self.neighbors < 1 or meta.get_coord("distance").size < 2:
            msg = "local_similarity needs neighbors >= 1, and two channels."
            raise ParameterError(msg)
        out, plan = self._metadata(meta)
        plan["window"] = _samples(meta, self.window, self.samples)
        plan["lags"] = _samples(meta, self.max_lag, self.samples, odd=False)
        return out, {**plan, "neighbors": self.neighbors}

    def numpy_kernel(self, data, *, axes, window, neighbors, lags):
        """Return each channel's mean, over neighbours, of its best |CC|."""
        x = self._work(data, axes)
        count, size = len(x), x.shape[-1]
        padded = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(lags, lags)])
        root = np.sqrt(_window_sum(np.abs(padded) ** 2, window))
        total = np.zeros(root[..., :size].shape, root.dtype)
        near = min(neighbors, count - 1)
        for k in [*range(-near, 0), *range(1, near + 1)]:
            # Channels i, and their neighbours i + k.
            i = slice(max(-k, 0), count - max(k, 0))
            j = slice(max(k, 0), count - max(-k, 0))
            best = np.zeros(total[i].shape, total.dtype)
            for lag in range(2 * lags + 1):
                other = padded[j, ..., lag : lag + size]
                cross = np.abs(_window_sum(x[i] * np.conj(other), window))
                norm = root[i, ..., lags : lags + size] * root[j, ..., lag : lag + size]
                best = np.maximum(best, _divide(cross, norm))
            total[i] += best
        channel = np.arange(count)
        have = np.minimum(channel, near) + np.minimum(count - 1 - channel, near)
        total /= have.reshape(-1, *[1] * (x.ndim - 1))
        return self._done(total, axes, data.dtype)


class Semblance(_Coherence):
    r"""
    Windowed semblance of linear moveouts, over a grid of slownesses.

    For each time $t$ and slowness $p$, with $B_i(t) = u_i(t + p(x_i - x_0))$
    and $x_0$ the middle of the distance range, $\sum |\sum_i B_i|^2 / \sum
    M \sum_i |B_i|^2$ over a window centred on $t$ (Neidell & Taner 1971,
    doi:10.1190/1.1440186). $B$ is linearly interpolated; $M$ counts the
    channels whose $t + p(x_i - x_0)$ is within the data, which alone are
    summed. In [0, 1]; about $1/M$ for noise.

    Parameters
    ----------
    slowness
        Increasing slownesses; a quantity, or numbers in time over distance
        units (s/m for most DAS). Positive moves toward greater distance.
    window
        The window; a quantity, or a number in time units or samples. Odd in
        samples; rounded up to odd otherwise.
    samples
        If True, a number `window` is samples.

    Examples
    --------
    >>> import dascore as dc
    >>> import numpy as np
    >>> patch = dc.get_example_patch()
    >>> scan = patch.experimental.semblance(np.linspace(-1e-3, 1e-3, 21), 0.05)
    >>> assert scan.dims == ("slowness", "time")
    """

    __version__ = "0.1"
    slowness: Any
    window: Any
    samples: bool = False

    @staticmethod
    def semblance(patch, /, slowness: Any, window: Any, samples: bool = False):
        """Windowed semblance of linear moveouts, over a grid of slownesses."""
        return Semblance(slowness=slowness, window=window, samples=samples).run(patch)

    def get_metadata(self, meta):
        """Return slowness in place of distance, and each slowness's shifts."""
        window = _samples(meta, self.window, self.samples)
        time, distance = meta.get_coord("time"), meta.get_coord("distance")
        units = [dc.get_quantity(x.units) for x in (time, distance)]
        units = None if None in units else units[0] / units[1]
        slowness = np.atleast_1d(convert_units(self.slowness, units))
        if not (
            slowness.dtype.kind in "iuf"
            and slowness.ndim == 1
            and np.isfinite(slowness).all()
            and (np.diff(slowness) > 0).all()
        ):
            msg = f"slowness must be finite and increasing, not {self.slowness!r}."
            raise ParameterError(msg)
        coords = (
            meta.coords.drop_associated("distance", None)
            .update(distance=slowness)
            .rename_coord(distance="slowness")
            .set_units(slowness=units)
        )
        out, plan = self._metadata(meta, coords)
        offsets = distance.values - (distance.min() + distance.max()) / 2
        shifts = slowness[:, None] * offsets / dc.to_float(time.step)
        return out, {**plan, "window": window, "shifts": shifts}

    def numpy_kernel(self, data, *, axes, window, shifts):
        """Return the semblance of each row of shifts, one at a time."""
        x = self._work(data, axes)
        size = x.shape[-1]
        shape = (len(x), *[1] * (x.ndim - 2), size)
        real = np.finfo(x.dtype).dtype
        rows = []
        for row in shifts:
            at = (np.arange(size) + row[:, None]).reshape(shape)
            low = np.floor(at)
            inside = (at >= 0) & (at <= size - 1)
            index = np.clip(low, 0, size - 1).astype(np.intp)
            a = np.take_along_axis(x, index, -1)
            b = np.take_along_axis(x, np.minimum(index + 1, size - 1), -1)
            traces = np.where(inside, a + (at - low).astype(real) * (b - a), 0)
            stack = np.abs(traces.sum(axis=0)) ** 2
            power = inside.sum(axis=0, dtype=real) * (np.abs(traces) ** 2).sum(axis=0)
            rows.append(_divide(_window_sum(stack, window), _window_sum(power, window)))
        return self._done(np.stack(rows), axes, data.dtype)
