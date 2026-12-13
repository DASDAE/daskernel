"""Experimental operations which multiply a spectrum by a gain from metadata."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import dascore as dc
import numpy as np
from dascore.exceptions import ParameterError, PatchAttributeError
from dascore.units import convert_units

# The data_type each rescales to.
_RESCALED = {"strain": "velocity", "strain_rate": "acceleration"}


def _positive(value, units, name: str) -> float:
    """Return a positive finite number, from a quantity in `units` too."""
    number = convert_units(value, units)
    if isinstance(number, Real) and math.isfinite(number) and number > 0:
        return float(number)
    msg = f"{name} must be a positive number, got {value!r}."
    raise ParameterError(msg)


def _frequencies(meta, dim: str, real: bool = False):
    """Return a dimension's FFT frequencies, along its axis, and its units."""
    coord = meta.get_coord(dim, require_evenly_sampled=True)
    get = np.fft.rfftfreq if real else np.fft.fftfreq
    shape = [1] * meta.ndim
    shape[meta.get_axis(dim)] = -1
    freqs = get(len(coord), dc.to_float(coord.step)).reshape(shape)
    return freqs, dc.get_quantity(coord.units)


class _SpectralGain(dc.PatchProcessor):
    """Multiply the real FFT over `axes`, the last real, by `_gain` of the plan."""

    name = None

    def get_dtype(self, dtype):
        """Keep floats and complex; make the rest float64."""
        return dtype if dtype.kind in "fc" else np.dtype(np.float64)

    @staticmethod
    def _gain(xp, *, gain):
        """Return the gain, given the array namespace and the plan."""
        return gain

    def numpy_kernel(self, data, *, axes, **plan):
        """Return the data with their spectrum multiplied by the gain."""
        if data.dtype.kind == "c":
            real, imag = (
                self.numpy_kernel(x, axes=axes, **plan) for x in (data.real, data.imag)
            )
            return real + 1j * imag
        spectrum = np.fft.rfftn(data, axes=axes)
        spectrum *= self._gain(np, **plan).astype(spectrum.real.dtype, copy=False)
        out = np.fft.irfftn(spectrum, s=[data.shape[x] for x in axes], axes=axes)
        return out.astype(self.get_dtype(data.dtype), copy=False)


class FkRescale(_SpectralGain):
    r"""
    Convert strain to particle velocity, or strain rate to acceleration.

    Multiplies the (distance, time) spectrum by the apparent velocity, so a
    plane wave $u(t - x/c)$ gives $-c$ times its strain (Lindsey et al. 2020,
    doi:10.1029/2019JB018145). From half of `max_velocity` the gain is
    tapered (cosine) to zero at it; $k = 0$ gives zero.

    Parameters
    ----------
    max_velocity
        Apparent velocity at which the gain reaches zero; a quantity, or a
        number in the coordinates' units (m/s for most DAS).

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch().update_attrs(data_type="strain")
    >>> velocity = patch.taper(time=0.05).experimental.fk_rescale()
    >>> assert velocity.attrs.data_type == "velocity"
    """

    __version__ = "0.1"
    max_velocity: Any = 30_000
    required_dims = ("distance", "time")

    @staticmethod
    def fk_rescale(patch, /, max_velocity: Any = 30_000):
        """Convert strain to velocity, or strain rate to acceleration."""
        return FkRescale(max_velocity=max_velocity).run(patch)

    def get_metadata(self, meta):
        """Return the rescaled metadata, and the gain over (distance, time)."""
        if (data_type := _RESCALED.get(meta.attrs.data_type)) is None:
            msg = (
                f"fk_rescale needs strain or strain_rate, not {meta.attrs.data_type!r}."
            )
            raise PatchAttributeError(msg)
        k, distance = _frequencies(meta, "distance")
        f, time = _frequencies(meta, "time", real=True)
        units = None if distance is None or time is None else distance / time
        top = _positive(self.max_velocity, units, "max_velocity")
        data_units = dc.get_quantity(meta.attrs.data_units)
        data_units = None if data_units is None or units is None else data_units * units
        attrs = meta.attrs.update(data_type=data_type, data_units=data_units)
        axes = (meta.get_axis("distance"), meta.get_axis("time"))
        return meta.new(attrs=attrs), {"axes": axes, "k": k, "f": f, "top": top}

    @staticmethod
    def _gain(xp, *, k, f, top):
        """Return f / k, which is -c, tapered to zero at `top`; 0 at k = 0."""
        velocity = f / xp.where(k == 0, xp.inf, k)
        taper = xp.clip(2 * xp.abs(velocity) / top - 1, 0, 1)
        return velocity * (0.5 + 0.5 * xp.cos(xp.pi * taper))


class GaugeResponse(_SpectralGain):
    r"""
    Simulate, or remove, the response of a gauge length along distance.

    Multiplies the spectrum by $\sin(\pi k L) / (\pi k L)$, $k$ in cycles per
    distance, which is a mean over the gauge (Dean et al. 2017,
    doi:10.1111/1365-2478.12419; Hubbard et al. 2022, doi:10.3390/s22124589).
    Inverted, it divides by it, or by `water_level` of its sign where smaller.

    Parameters
    ----------
    gauge_length
        The gauge length $L$; a quantity, or a number in distance units.
    invert
        If True, remove the response rather than apply it.
    water_level
        The least magnitude inverting divides by; the response peaks at one.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch()
    >>> gauged = patch.experimental.gauge_response(10)
    >>> restored = gauged.experimental.gauge_response(10, invert=True)
    """

    __version__ = "0.1"
    gauge_length: Any
    invert: bool = False
    water_level: float = 0.1
    required_dims = ("distance",)

    @staticmethod
    def gauge_response(
        patch, /, gauge_length: Any, invert: bool = False, water_level: float = 0.1
    ):
        """Simulate, or remove, the response of a gauge length."""
        return GaugeResponse(
            gauge_length=gauge_length, invert=invert, water_level=water_level
        ).run(patch)

    def get_metadata(self, meta):
        """Return the metadata, unchanged, and the gain along distance."""
        k, units = _frequencies(meta, "distance", real=True)
        length = _positive(self.gauge_length, units, "gauge_length")
        level = _positive(self.water_level, None, "water_level")
        gain = np.sinc(k * length)
        if self.invert:
            gain = 1 / np.where(
                gain < 0, np.minimum(gain, -level), np.maximum(gain, level)
            )
        return meta, {"axes": (meta.get_axis("distance"),), "gain": gain}
