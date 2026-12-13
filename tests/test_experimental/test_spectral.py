"""Analytic checks of the experimental processors."""

from __future__ import annotations

import dascore as dc
import numpy as np
import pytest
from dascore.exceptions import ParameterError, PatchAttributeError, UnitError

from daskernel.experimental import FkRescale
from tests.test_experimental.calls import CALLS, PATCH

# Sampling in m and s; each wave below fits whole periods in both.
NX, DX, NT, DT = 200, 2.0, 500, 0.004
X = np.arange(NX)[:, None] * DX
T = np.arange(NT)[None, :] * DT
# Wavenumbers on the distance grid's bins, in 1/m, their phases, and a trace.
KAPPAS = np.array([1, 7, 20])[:, None, None] / (NX * DX)
PHASES = np.array([0.4, 2.1, 1.0])[:, None, None]
TRACE = np.cos(2 * np.pi * 3 * T) + 0.5 * np.sin(2 * np.pi * 11 * T)
WAVES = np.sin(2 * np.pi * KAPPAS * X + PHASES).sum(axis=0) * TRACE


def _patch(data, data_type="strain", **attrs):
    """Return (distance, time) data as a patch, in m and s."""
    coords = {"distance": X[:, 0], "time": dc.to_datetime64(T[0])}
    attrs = {"data_type": data_type, **attrs}
    patch = dc.Patch(data=data, coords=coords, dims=("distance", "time"), attrs=attrs)
    return patch.set_units(distance="m")


def _plane_wave(c):
    """Return the strain and particle velocity of u = sum cos(2 pi f (t - x/c) + p)."""
    freqs = np.array([5, 10, 20])[:, None, None]
    sine = np.sin(2 * np.pi * freqs * (T - X / c) + PHASES)
    strain = (2 * np.pi * freqs / c * sine).sum(axis=0)
    velocity = (-2 * np.pi * freqs * sine).sum(axis=0)
    return strain, velocity


def _assert_close(actual, expected):
    """Assert values agree to near double precision, relative to the largest."""
    atol = 1e-10 * np.abs(expected).max()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


class TestFkRescale:
    """Strain to particle velocity, and strain rate to acceleration."""

    @pytest.mark.parametrize("c", [2000, -2000])
    @pytest.mark.parametrize("dims", [("distance", "time"), ("time", "distance")])
    def test_plane_wave(self, c, dims):
        """A plane wave's strain, rescaled, is its particle velocity."""
        strain, velocity = _plane_wave(c)
        out = _patch(strain).transpose(*dims).experimental.fk_rescale()
        _assert_close(out.data, _patch(velocity).transpose(*dims).data)

    @pytest.mark.parametrize(
        ("ratio", "weight"), [(2, 1), (4 / 3, 0.5), (1, 0), (0.5, 0)]
    )
    def test_max_velocity(self, ratio, weight):
        """Apparent velocities from half max_velocity are tapered to zero at it."""
        strain, velocity = _plane_wave(2000)
        out = _patch(strain).experimental.fk_rescale(max_velocity=2000 * ratio)
        np.testing.assert_allclose(out.data, weight * velocity, atol=1e-8)

    def test_common_mode(self):
        """Strain the same on every channel, k = 0, gives no velocity."""
        strain = np.broadcast_to(np.sin(2 * np.pi * 10 * T), (NX, NT))
        out = _patch(strain).experimental.fk_rescale()
        np.testing.assert_allclose(out.data, 0, atol=1e-10)

    def test_quantity(self):
        """max_velocity may be a quantity, converted to the coordinates' units."""
        patch = _patch(_plane_wave(2000)[0])
        out = patch.experimental.fk_rescale(max_velocity=dc.get_quantity("3 km/s"))
        _assert_close(out.data, patch.experimental.fk_rescale(max_velocity=3000).data)

    @pytest.mark.parametrize(
        ("data_type", "units", "new_type", "new_units"),
        [
            ("strain", "strain", "velocity", "m/s"),
            ("strain_rate", "1/s", "acceleration", "m/s^2"),
        ],
    )
    def test_attrs(self, data_type, units, new_type, new_units):
        """data_type and data_units follow, as DASCore's strain conversions set them."""
        patch = _patch(np.zeros((NX, NT)), data_type, data_units=units)
        attrs = patch.experimental.fk_rescale().attrs
        assert attrs.data_type == new_type
        assert dc.get_quantity(attrs.data_units) == dc.get_quantity(new_units)

    def test_no_units(self):
        """Data units need a distance with units too; otherwise there are none."""
        patch = _patch(np.zeros((NX, NT)), data_units="strain")
        out = patch.set_units(distance=None).experimental.fk_rescale()
        assert out.attrs.data_units is None

    def test_plan_is_small(self):
        """Planning holds one row per axis, not the distance x frequency gain."""
        patch = _patch(np.zeros((NX, NT)))
        _, plan = FkRescale().get_metadata(patch)
        assert all(np.size(value) <= max(NX, NT) for value in plan.values())

    @pytest.mark.parametrize("data_type", ["velocity", ""])
    def test_data_type(self, data_type):
        """Only strain and strain rate are rescaled."""
        with pytest.raises(PatchAttributeError, match="strain"):
            _patch(np.zeros((NX, NT)), data_type).experimental.fk_rescale()


class TestGaugeResponse:
    """The response of a gauge of length L, simulated or removed."""

    def test_boxcar(self):
        """Forward is the mean over L about each channel, for band-limited data."""
        # kL of 0.075, 0.525 and 1.5, past the response's first zero.
        length = 30
        ends = [
            np.cos(2 * np.pi * KAPPAS * (X + x * length / 2) + PHASES) for x in (-1, 1)
        ]
        mean = ((ends[0] - ends[1]) / (2 * np.pi * KAPPAS * length)).sum(axis=0)
        out = _patch(WAVES).experimental.gauge_response(length)
        _assert_close(out.data, mean * TRACE)

    def test_round_trip(self):
        """Inverted, a forward run gives back data above the water level."""
        out = _patch(WAVES).experimental.gauge_response(30)
        _assert_close(out.experimental.gauge_response(30, invert=True).data, WAVES)

    @pytest.mark.parametrize(("length", "gain"), [(19, 10), (21, -10)])
    def test_water_level(self, length, gain):
        """Below the water level, the response is the level, of its sign."""
        # kL of 0.95 and 1.05, about the first zero.
        data = np.sin(2 * np.pi * KAPPAS[2] * X) * TRACE
        out = _patch(data).experimental.gauge_response(length, invert=True)
        _assert_close(out.data, gain * data)

    def test_quantity(self):
        """gauge_length may be a quantity, converted to the distance units."""
        patch = _patch(WAVES)
        out = patch.experimental.gauge_response(dc.get_quantity("0.03 km"))
        _assert_close(out.data, patch.experimental.gauge_response(30).data)


class TestCalls:
    """Each call, each option, on any dtype and refusing what cannot apply."""

    @pytest.mark.parametrize(
        "name", [x for x in CALLS if x.startswith(("fk_rescale", "gauge_response"))]
    )
    @pytest.mark.parametrize(
        ("dtype", "result"),
        [
            ("float32", "float32"),
            ("float64", "float64"),
            ("int32", "float64"),
            ("complex64", "complex64"),
        ],
    )
    def test_dtype(self, name, dtype, result):
        """Floats keep their precision, as DASCore's; complex runs on its parts."""
        call, values = CALLS[name], 1000 * PATCH.data
        if np.dtype(dtype).kind == "c":
            values = values + 1j * values[::-1]
        given = PATCH.new(data=values.astype(dtype))
        out = call(given)
        parts = [given.data.real, given.data.imag]
        real, imag = (call(PATCH.new(data=x.astype(np.float64))).data for x in parts)
        expected = real + 1j * imag
        assert out.dtype == np.dtype(result)
        atol = 1e-5 * np.abs(expected).max()
        np.testing.assert_allclose(out.data, expected, rtol=0, atol=atol)

    @pytest.mark.parametrize(
        "call",
        [
            lambda x: x.experimental.fk_rescale(max_velocity=0),
            lambda x: x.experimental.fk_rescale(max_velocity=np.nan),
            lambda x: x.experimental.fk_rescale(max_velocity="fast"),
            lambda x: x.experimental.gauge_response(-1),
            lambda x: x.experimental.gauge_response(np.inf),
            lambda x: x.experimental.gauge_response(10, invert=True, water_level=0),
        ],
    )
    def test_not_positive(self, call):
        """A length, velocity or level which is not a positive number is refused."""
        with pytest.raises(ParameterError, match="positive"):
            call(PATCH)

    @pytest.mark.parametrize(
        "call",
        [
            lambda x: x.experimental.fk_rescale(max_velocity=dc.get_quantity("1 m")),
            lambda x: x.experimental.gauge_response(dc.get_quantity("1 s")),
            lambda x: x.set_units(distance=None).experimental.gauge_response(
                dc.get_quantity("1 m")
            ),
        ],
    )
    def test_units(self, call):
        """A quantity of other units, or for a coordinate with none, is refused."""
        with pytest.raises(UnitError):
            call(PATCH)
