"""Template matching, on cases whose scores are known."""

from __future__ import annotations

import dascore as dc
import numpy as np
import pytest
from dascore.exceptions import ParameterError

# Channels, samples, template samples and the time step in s.
NX, NT, M, DT = 8, 400, 50, 0.01
NOISE = np.random.default_rng(0).standard_normal((NX, NT))
DIMS = [("distance", "time"), ("time", "distance")]


def _patch(data, start=0.0, distance=None):
    """Return (distance, time) data as a patch, 2 m and DT s apart."""
    distance = np.arange(len(data)) * 2.0 if distance is None else distance
    time = dc.to_datetime64(start + np.arange(data.shape[1]) * DT)
    coords = {"distance": distance, "time": time}
    patch = dc.Patch(data=data, coords=coords, dims=("distance", "time"))
    return patch.set_units(distance="m")


def _cut(patch, start, size=M):
    """Return `size` samples of a patch from sample `start`."""
    return patch.select(time=(start, start + size), samples=True)


def _match(patch, template, **kwargs):
    """Return a patch's match with a template, as (distance, time) data."""
    out = patch.experimental.template_match(template, **kwargs)
    return out.transpose("distance", "time")


class TestTemplateMatch:
    """Sliding normalized cross-correlation, channel by channel, then averaged."""

    @pytest.mark.parametrize("dims", DIMS)
    @pytest.mark.parametrize("stack", [True, False])
    def test_finds_itself(self, dims, stack):
        """A template cut from the data scores 1 at its own start time."""
        patch = _patch(NOISE)
        template = _cut(patch, 123).transpose(*dims[::-1])
        out = _match(patch.transpose(*dims), template, stack=stack)
        assert out.shape == (1 if stack else NX, NT - M + 1)
        np.testing.assert_allclose(out.data.max(axis=-1), 1, atol=1e-10)
        time, start = out.get_coord("time"), template.get_coord("time").min()
        assert (time.values[out.data.argmax(axis=-1)] == start).all()
        assert time.min() == patch.get_coord("time").min()
        assert time.step == patch.get_coord("time").step

    def test_buried(self):
        """The template, added to noise elsewhere, peaks where it was put."""
        wave = np.random.default_rng(1).standard_normal((NX, M))
        data = NOISE.copy()
        data[:, 300 : 300 + M] += 2 * wave
        out = _match(_patch(data), _patch(wave, start=99))
        assert out.data.argmax() == 300
        assert 0.8 < out.data.max() < 1

    def test_polarity(self):
        """A template of flipped sign scores -1 where it matches."""
        patch = _patch(NOISE)
        out = _match(patch, _cut(patch, 40) * -1)
        assert out.data.argmin() == 40
        np.testing.assert_allclose(out.data.min(), -1, atol=1e-10)

    @pytest.mark.parametrize("value", [0.0, 3.3])
    def test_constant(self, value):
        """Constant data, or a constant template, score 0."""
        constant = _patch(np.full((NX, NT), value))
        assert not _match(constant, _cut(_patch(NOISE), 10), stack=False).data.any()
        assert not _match(_patch(NOISE), _cut(constant, 10), stack=False).data.any()

    def test_flat_stretch(self):
        """Windows in a flat stretch, even after a loud one, score 0; others not."""
        data = NOISE.copy()
        data[:, 60:120] *= 1e6
        data[:, 120:220] = 3.0
        out = _match(_patch(data), _cut(_patch(NOISE), 10), stack=False).data
        assert not out[:, 120 : 220 - M + 1].any()
        assert out[:, :120].all()

    @pytest.mark.parametrize("value", [np.nan, np.inf])
    def test_not_finite(self, value):
        """A NaN or infinity makes NaN the windows holding it, as rolling ops do."""
        data = NOISE.copy()
        data[2, 200] = value
        template = _cut(_patch(NOISE), 10)
        out = _match(_patch(data), template, stack=False).data
        expected = _match(_patch(NOISE), template, stack=False).data
        nan = np.isnan(out)
        assert nan[2, 200 - M + 1 : 201].all() and nan.sum() == M
        np.testing.assert_allclose(out[~nan], expected[~nan], atol=1e-12)
        assert np.isnan(_match(_patch(data), template).data).sum() == M

    def test_subset(self):
        """A template on some channels scores those, in its order, and their mean."""
        patch = _patch(NOISE).update_coords(latitude=("distance", np.arange(NX)))
        full = _match(patch, _cut(patch, 10), stack=False)
        rows = [5, 1, 2]
        distance = np.array(rows) * 2.0
        part = _patch(NOISE[rows, 10 : 10 + M], 10 * DT, distance)
        out = _match(patch, part, stack=False)
        np.testing.assert_array_equal(out.get_coord("distance").values, distance)
        np.testing.assert_allclose(out.data, full.data[rows], atol=1e-12)
        stacked = _match(patch, part)
        assert stacked.coords == out.mean("distance").coords
        np.testing.assert_allclose(stacked.data, out.mean("distance").data)

    def test_many_channels(self):
        """Channels run in blocks give what each gives alone."""
        patch = dc.get_example_patch()
        template = patch.select(time=(100, 150), samples=True)
        out = patch.experimental.template_match(template, stack=False)
        one = patch.experimental.template_match(template.select(distance=(250, 250)))
        np.testing.assert_allclose(out.select(distance=(250, 250)).data, one.data)

    @pytest.mark.parametrize("distance", [[3.0, 2.0, 1.0], [0.0, 3.2, 1.1]])
    def test_distance_order(self, distance):
        """Data distances in any order are matched by value."""
        distance, rows = np.array(distance), [2, 0]
        patch = _patch(NOISE[:3], distance=distance)
        out = _match(patch, _patch(NOISE[rows, 10 : 10 + M], 0, distance[rows]))
        np.testing.assert_allclose(out.data[0, 10], 1, atol=1e-10)

    def test_attrs(self):
        """Scores are correlations, without units; coordinates keep theirs."""
        patch = _patch(NOISE).update_attrs(data_units="m/s", data_type="velocity")
        out = _match(patch, _cut(patch, 10))
        assert out.attrs.data_type == "correlation"
        assert out.attrs.data_units is None
        assert out.get_coord("distance").units == dc.get_quantity("m")

    def test_template_units(self):
        """A template's distances in other units are converted to the data's."""
        patch = _patch(NOISE)
        template = _cut(patch, 10)
        out = _match(patch, template.convert_units(distance="km"))
        np.testing.assert_allclose(out.data, _match(patch, template).data)

    def test_ids(self):
        """A result's id follows its template, as well as its data."""
        patch = _patch(NOISE)
        ids = [_match(patch, _cut(patch, x)).attrs.data_id for x in (10, 10, 20)]
        assert ids[0] == ids[1] != ids[2]

    @pytest.mark.parametrize(
        ("dtype", "result"),
        [
            ("float16", "float64"),
            ("float32", "float32"),
            ("float64", "float64"),
            ("int32", "float64"),
        ],
    )
    def test_dtype(self, dtype, result):
        """Single precision stays single; the rest become float64."""
        values = np.round(100 * NOISE)
        patch = _patch(values.astype(dtype))
        out = _match(patch, _cut(patch, 10), stack=False)
        expected = _match(_patch(values), _cut(_patch(values), 10), stack=False)
        assert out.dtype == np.dtype(result)
        np.testing.assert_allclose(out.data, expected.data, atol=1e-5)

    @pytest.mark.parametrize(("dtype", "offset"), [("float32", 1e3), ("float64", 1e7)])
    def test_offset(self, dtype, offset):
        """An offset changes no score, in single precision too."""
        patch, offset = _patch(NOISE), _patch((NOISE + offset).astype(dtype))
        out = _match(offset, _cut(offset, 10), stack=False)
        expected = _match(patch, _cut(patch, 10), stack=False)
        np.testing.assert_allclose(out.data, expected.data, atol=1e-3)

    def test_local_offset(self):
        """A small change on a local offset is still a change."""
        data = _patch(np.array([[0, 0, 100, 100.001, 0, 0]], np.float32))
        out = _match(data, _patch(np.array([[0.0, 1.0]])), stack=False)
        np.testing.assert_allclose(out.data[0], [0, 1, 1, -1, 0], atol=1e-6)

    @pytest.mark.parametrize(("dtype", "scale"), [("float32", 1e12), ("float64", 1e80)])
    def test_huge(self, dtype, scale):
        """Huge values match themselves."""
        patch = _patch((NOISE * scale).astype(dtype))
        out = _match(patch, _cut(patch, 100), stack=False)
        np.testing.assert_allclose(out.data[:, 100], 1, atol=1e-6)

    def test_loud_then_quiet(self):
        """Quiet windows after a long loud stretch score as Pearson's do."""
        values = np.random.default_rng(3).standard_normal(100_000)
        values[:50_000] *= 1e6
        patch = _patch(values[None].astype(np.float32))
        values = patch.data[0].astype(np.float64)
        out = _match(patch, _cut(patch, 80_000), stack=False).data[0]
        lags = np.r_[49_900:50_200, 50_200 : len(out) : 149]
        wave = values[80_000 : 80_000 + M]
        expected = [np.corrcoef(values[x : x + M], wave)[0, 1] for x in lags]
        np.testing.assert_allclose(out[lags], expected, atol=1e-5)

    @pytest.mark.parametrize(
        ("call", "match"),
        [
            (lambda x: _match(x, _cut(x, 10).data), "Patch"),
            (
                lambda x: _match(x, _cut(x.decimate(time=2, filter_type=None), 10)),
                "step",
            ),
            (lambda x: _match(x, _cut(x, 10).rename_coords(distance="depth")), "dims"),
            (
                lambda x: _match(x, _cut(x, 10).update_coords(distance_min=1)),
                "channels",
            ),
            (
                lambda x: _match(x, _cut(x, 10).update_coords(distance_min=99)),
                "channels",
            ),
            (lambda x: _match(_cut(x, 0, M - 1), _cut(x, 10)), "longer"),
            (lambda x: _match(x, _cut(x, 10) * 1j), "real"),
        ],
    )
    def test_refused(self, call, match):
        """Templates which cannot be matched against the data are refused."""
        with pytest.raises(ParameterError, match=match):
            call(_patch(NOISE))
