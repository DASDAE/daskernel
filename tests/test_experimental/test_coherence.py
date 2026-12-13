"""Analytic checks of the experimental coherence processors."""

from __future__ import annotations

import tracemalloc

import dascore as dc
import numpy as np
import pytest
from dascore.exceptions import CoordError, ParameterError, UnitError

from tests.test_experimental.calls import CALLS, PATCH

DT = 0.004
RNG = np.random.default_rng(42)
# Slownesses in s/m; a step of 0.0005 s/m is 0.25 samples per 2 m channel.
SLOWNESS = np.linspace(-0.004, 0.004, 17)
DIMS = [("distance", "time"), ("time", "distance")]


def _patch(data, **attrs):
    """Return (distance, time) data as a patch, channels 2 m apart."""
    nx, nt = data.shape
    coords = {
        "distance": np.arange(nx) * 2.0,
        "time": dc.to_datetime64(np.arange(nt) * DT),
    }
    patch = dc.Patch(data=data, coords=coords, dims=("distance", "time"), attrs=attrs)
    return patch.set_units(distance="m")


def _ricker(t, f=10.0):
    """Return a Ricker wavelet of peak frequency f."""
    a = (np.pi * f * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


class TestLocalSimilarity:
    """Mean windowed |normalized CC| of each channel with its neighbours."""

    @pytest.mark.parametrize("dims", DIMS)
    @pytest.mark.parametrize("sign", [1, -1, 1j])
    def test_same(self, dims, sign):
        """Channels alike but for polarity, or phase, give one."""
        trace = [1, 1j if sign == 1j else 0] @ RNG.normal(size=(2, 500))
        data = trace * sign ** np.arange(20)[:, None]
        out = _patch(data).transpose(*dims).experimental.local_similarity(0.1)
        assert out.dims == dims
        np.testing.assert_allclose(out.data, 1)

    def test_noise(self):
        """Independent noise gives the mean |CC| of N samples, sqrt(2 / (pi N))."""
        patch = _patch(RNG.normal(size=(50, 2000)))
        out = patch.experimental.local_similarity(101, samples=True)
        mean = out.data[:, 50:-50].mean()
        assert mean == pytest.approx(np.sqrt(2 / (np.pi * 101)), rel=0.1)

    def test_lag(self):
        """A moveout of s samples a channel is matched by max_lag s, to the ends."""
        trace = RNG.normal(size=600)
        patch = _patch(np.stack([trace[100 - 3 * i : 600 - 3 * i] for i in range(20)]))
        found = patch.experimental.local_similarity(51, max_lag=3, samples=True)
        np.testing.assert_allclose(found.data, 1)
        assert patch.experimental.local_similarity(51, samples=True).data.max() < 0.5

    def test_edges(self):
        """Each channel averages the neighbours it has; windows end with the data."""
        a, b = RNG.normal(size=(2, 500))
        call = _patch(np.stack([a, b])).experimental.local_similarity
        pair = call(51, neighbors=5, samples=True).data[0]
        a0, b0 = a[:26], b[:26]
        assert pair[0] == pytest.approx(abs(a0 @ b0) / np.sqrt(a0 @ a0 * (b0 @ b0)))
        patch = _patch(np.stack([a, b, a, b]))
        out = patch.experimental.local_similarity(51, neighbors=2, samples=True)
        third, half = (2 * pair + 1) / 3, (pair + 1) / 2
        np.testing.assert_allclose(out.data, [half, third, third, half])

    def test_units(self):
        """Window and lag in samples, seconds or quantities agree; no data units."""
        patch = _patch(RNG.normal(size=(10, 500)), data_units="strain")
        call = patch.experimental.local_similarity
        expected = call(13, max_lag=2, samples=True)
        assert expected.attrs.data_units is None
        q = dc.get_quantity
        for out in (call(0.05, max_lag=0.008), call(q("50 ms"), max_lag=q("8 ms"))):
            np.testing.assert_array_equal(out.data, expected.data)

    def test_nan(self):
        """A NaN spoils the windows which read it, as rolling windows do."""
        data = RNG.normal(size=(10, 500))
        data[4, 200] = np.nan
        out = _patch(data).experimental.local_similarity(51, samples=True)
        expected = np.zeros(data.shape, bool)
        expected[3:6, 175:226] = True
        np.testing.assert_array_equal(np.isnan(out.data), expected)


class TestSemblance:
    """Windowed semblance of linear moveouts over a slowness grid."""

    @pytest.mark.parametrize("dims", DIMS)
    @pytest.mark.parametrize("slowness", [0.0015, -0.0015])
    def test_plane_wave(self, dims, slowness):
        """A plane wave peaks at its slowness, with fractional shifts."""
        x, t = np.arange(21)[:, None] * 2.0, np.arange(500) * DT
        patch = _patch(_ricker(t - 1 - slowness * (x - 20))).transpose(*dims)
        out = patch.experimental.semblance(SLOWNESS, 0.05)
        assert out.dims == tuple("slowness" if x == "distance" else x for x in dims)
        at_peak = out.transpose("slowness", "time").data[:, 250]
        assert SLOWNESS[np.argmax(at_peak)] == pytest.approx(slowness)
        assert at_peak.max() > 0.99

    @pytest.mark.parametrize("slowness", [0.0015, -0.0015])
    def test_ramp(self, slowness):
        """Interpolation is exact for a ramp: one at its slowness, to the ends."""
        x, t = np.arange(20)[:, None] * 2.0, np.arange(500) * DT
        patch = _patch(t - 1 - slowness * (x - 19))
        out = patch.experimental.semblance([slowness], 0.05)
        np.testing.assert_allclose(out.data, 1, rtol=0, atol=1e-12)

    def test_time(self):
        """Time is when the moveout crosses the middle of the distance range."""
        data = np.zeros((21, 500))
        data[np.arange(21), 240 + np.arange(21)] = 1
        out = _patch(data).experimental.semblance([0.002], 1, samples=True)
        np.testing.assert_array_equal(out.data[0], np.arange(500) == 250)

    @pytest.mark.parametrize("value", [3.0, 3 + 4j])
    def test_constant(self, value):
        """Constant data give one at every time and slowness."""
        out = _patch(np.full((20, 500), value)).experimental.semblance(SLOWNESS, 0.05)
        np.testing.assert_allclose(out.data, 1)

    def test_noise(self):
        """Independent noise on N channels gives about 1 / N; windows end with it."""
        data = RNG.normal(size=(20, 2000))
        out = _patch(data).experimental.semblance(SLOWNESS, 101, samples=True)
        assert out.data[:, 300:-300].mean() == pytest.approx(1 / 20, rel=0.1)
        first = data[:, :51]
        expected = (first.sum(axis=0) ** 2).sum() / (20 * (first**2).sum())
        assert out.data[8, 0] == pytest.approx(expected)

    def test_coords(self):
        """Slowness replaces distance, in time over distance units."""
        patch = _patch(RNG.normal(size=(20, 500)), data_units="strain")
        out = patch.experimental.semblance(SLOWNESS, 0.05)
        coord = out.get_coord("slowness")
        assert dc.get_quantity(coord.units) == dc.get_quantity("s/m")
        np.testing.assert_allclose(coord.values, SLOWNESS)
        assert out.get_coord("time") == patch.get_coord("time")
        assert out.attrs.data_units is None
        given = SLOWNESS * 1000 * dc.get_quantity("s/km")
        other = patch.experimental.semblance(given, 13, samples=True)
        np.testing.assert_allclose(other.data, out.data)

    def test_nan(self):
        """A NaN spoils only the windows which read it."""
        data = RNG.normal(size=(20, 1000))
        data[10, 500] = np.nan
        out = _patch(data).experimental.semblance(SLOWNESS, 51, samples=True).data
        assert np.isnan(out[:, 500]).all()
        assert np.isfinite(out[:, :400]).all() and np.isfinite(out[:, 600:]).all()
        # A whole-sample shift reads one sample, not its neighbour too.
        data = np.ones((2, 7))
        data[0, 3] = np.nan
        out = _patch(data).experimental.semblance([0], 1, samples=True)
        np.testing.assert_array_equal(np.isnan(out.data[0]), np.arange(7) == 3)

    def test_memory(self):
        """Many channels, in blocks, take less than the input's memory, still exact."""
        x, t = np.arange(200)[:, None] * 2.0, np.arange(20000) * DT
        patch = _patch(t - 40 - 0.0015 * (x - 199))
        tracemalloc.start()
        out = patch.experimental.semblance([0.0015], 0.05)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < patch.data.nbytes
        np.testing.assert_allclose(out.data, 1, rtol=0, atol=1e-10)


def _waves(slowness, nx=21, nt=500):
    """Return smooth noise moving at slowness, as (distance, time) data."""
    x, t = np.arange(nx)[:, None, None] * 2.0, np.arange(nt)[:, None] * DT
    f, phase = RNG.uniform(2, 15, 10), RNG.uniform(0, 2 * np.pi, 10)
    return np.sin(2 * np.pi * f * (t - slowness * x) + phase).sum(axis=-1)


class TestLocalSlowness:
    """The slowness of greatest semblance over neighbouring channels."""

    @pytest.mark.parametrize("dims", DIMS)
    @pytest.mark.parametrize("slowness", [0.0015, -0.0015])
    def test_plane_wave(self, dims, slowness):
        """A plane wave gives its slowness, and semblance near one, everywhere."""
        patch = _patch(_waves(slowness)).transpose(*dims)
        call = patch.experimental.local_slowness
        out, peak = (call(SLOWNESS, 0.05, 5, semblance=x) for x in (False, True))
        assert out.dims == peak.dims == dims
        np.testing.assert_allclose(out.data, slowness)
        assert peak.data.min() > 0.99

    def test_crossing(self):
        """Two waves crossing give each one's slowness away from the crossing."""
        x, t = np.arange(60)[:, None] * 2.0, np.arange(500) * DT
        arrival = 1 + 0.003 * (x - 59) * np.array([[1, -1]])
        data = sum(_ricker(t - arrival[:, [i]], 20) for i in range(2))
        out = _patch(data).experimental.local_slowness(SLOWNESS, 0.05, 5).data
        far = np.abs(x[:, 0] - 59) > 30
        at = np.round(arrival[far] / DT).astype(int)
        found = np.take_along_axis(out[far], at, axis=1)
        np.testing.assert_allclose(found, np.broadcast_to([0.003, -0.003], at.shape))

    @pytest.mark.parametrize("value", [0.0, 3.0, 0.1, np.float32(0.1)])
    def test_flat(self, value):
        """Flat data fit every slowness alike, to roundoff: the one nearest zero."""
        call = _patch(np.full((10, 200), value)).experimental.local_slowness
        np.testing.assert_array_equal(call(SLOWNESS, 0.05).data, 0)
        found = call([-0.003, 0.001, 0.002], 0.05).data
        np.testing.assert_allclose(found, 0.001, rtol=1e-6)

    @pytest.mark.parametrize(
        ("dtype", "result"),
        [("float32", "float32"), ("int32", "float64"), ("complex64", "float32")],
    )
    def test_dtype(self, dtype, result):
        """Single precision stays single, made real; the rest becomes double."""
        data = 1000 * _waves(0.001) * (1 + 1j if dtype[0] == "c" else 1)
        out = _patch(data.astype(dtype)).experimental.local_slowness(SLOWNESS, 0.05, 3)
        assert out.dtype == np.dtype(result)
        np.testing.assert_allclose(out.data, 0.001, rtol=1e-6)

    def test_units(self):
        """Slowness has time over distance units; given in any, it agrees."""
        patch = _patch(_waves(0.001), data_units="strain")
        out = patch.experimental.local_slowness(SLOWNESS, 0.05, 3)
        assert dc.get_quantity(out.attrs.data_units) == dc.get_quantity("s/m")
        assert out.coords == patch.coords
        given = SLOWNESS * 1000 * dc.get_quantity("s/km")
        other = patch.experimental.local_slowness(given, 13, 3, samples=True)
        np.testing.assert_array_equal(other.data, out.data)
        peak = patch.experimental.local_slowness(SLOWNESS, 0.05, 3, semblance=True)
        assert peak.attrs.data_units is None

    def test_nan(self):
        """A NaN spoils only the windows of the channels which stack it."""
        data = RNG.normal(size=(10, 500))
        data[4, 200] = np.nan
        out = _patch(data).experimental.local_slowness([0], 51, 2, samples=True)
        expected = np.zeros(data.shape, bool)
        expected[2:7, 175:226] = True
        np.testing.assert_array_equal(np.isnan(out.data), expected)

    def test_memory(self):
        """It takes a small multiple of the input's memory."""
        x, t = np.arange(100)[:, None] * 2.0, np.arange(20000) * DT
        patch = _patch(t - 40 - 0.001 * x)
        tracemalloc.start()
        out = patch.experimental.local_slowness([0, 0.001], 0.05, 3)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < 3 * patch.data.nbytes
        np.testing.assert_array_equal(out.data[:, 100:-100], 0.001)

    def test_uneven(self):
        """Unevenly spaced channels are refused."""
        patch = _patch(RNG.normal(size=(10, 100))).update_coords(
            distance=np.arange(10.0) ** 2
        )
        with pytest.raises(CoordError):
            patch.experimental.local_slowness([0], 0.05)


class TestCalls:
    """Each coherence call, on any dtype, and refusing what cannot apply."""

    @pytest.mark.parametrize(
        "name",
        [
            x
            for x in CALLS
            if x.startswith(("local_similarity", "semblance", "local_slowness/semb"))
        ],
    )
    @pytest.mark.parametrize(
        ("dtype", "double", "result"),
        [
            ("float32", "float64", "float32"),
            ("int32", "float64", "float64"),
            ("complex64", "complex128", "float32"),
        ],
    )
    def test_dtype(self, name, dtype, double, result):
        """Single precision stays single, made real; the rest becomes double."""
        values = 1000 * PATCH.data
        if np.dtype(dtype).kind == "c":
            values = values + 1j * values[::-1]
        given = values.astype(dtype)
        out = CALLS[name](PATCH.new(data=given))
        expected = CALLS[name](PATCH.new(data=given.astype(double)))
        assert out.dtype == np.dtype(result)
        np.testing.assert_allclose(out.data, expected.data, rtol=0, atol=1e-4)

    @pytest.mark.parametrize(
        "call",
        [
            lambda x: x.experimental.local_similarity(12, samples=True),
            lambda x: x.experimental.local_similarity(0.05, neighbors=0),
            lambda x: x.experimental.local_similarity(0.05, max_lag=-1, samples=True),
            lambda x: x.isel(distance=slice(0, 1)).experimental.local_similarity(1),
            lambda x: x.experimental.semblance([0.001, 0], 0.05),
            lambda x: x.experimental.semblance([np.nan], 0.05),
            lambda x: x.experimental.semblance("fast", 0.05),
            lambda x: x.experimental.local_slowness([0.001, 0], 0.05),
            lambda x: x.experimental.local_slowness([0], 0.05, neighbors=0),
            lambda x: x.isel(distance=slice(0, 1)).experimental.local_slowness([0], 1),
            lambda x: x.experimental.semblance([], 0.05),
            lambda x: x.experimental.local_slowness([], 3, samples=True),
        ],
    )
    def test_refused(self, call):
        """Even windows, no neighbours, and unordered slownesses are refused."""
        with pytest.raises(ParameterError):
            call(PATCH)

    @pytest.mark.parametrize(
        "call",
        [
            lambda x: x.experimental.local_similarity(dc.get_quantity("1 m")),
            lambda x: x.experimental.semblance(SLOWNESS * dc.get_quantity("m/s"), 0.05),
            lambda x: x.experimental.local_slowness(
                SLOWNESS * dc.get_quantity("m/s"), 1
            ),
            lambda x: x.set_units(distance=None).experimental.semblance(
                SLOWNESS * dc.get_quantity("s/m"), 0.05
            ),
        ],
    )
    def test_units(self, call):
        """A quantity of other units, or for a coordinate with none, is refused."""
        with pytest.raises(UnitError):
            call(PATCH)

    @pytest.mark.parametrize(
        ("call", "copies"),
        [
            (lambda x: x.experimental.semblance([0], 13, samples=True), 0.5),
            (lambda x: x.experimental.local_slowness([0], 13, 1, samples=True), 2.5),
        ],
    )
    def test_integer_memory(self, call, copies):
        """Integers are made floats a channel at a time, not all at once."""
        patch = _patch(np.ones((200, 20000), np.int16))
        tracemalloc.start()
        call(patch)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert peak < copies * patch.data.size * 8
