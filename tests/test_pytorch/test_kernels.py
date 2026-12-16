"""Conformance of the PyTorch kernels with DASCore's NumPy kernels; see `harness`."""

from __future__ import annotations

import functools
import math
import re

import dascore as dc
import numpy as np
import pytest
import torch
from torch._inductor.utils import run_and_get_code

from daskernel.experimental import (
    LocalSimilarity,
    LocalSlowness,
    Semblance,
    TemplateMatch,
)
from daskernel.pytorch import _coherence
from tests.harness import (
    NEEDS_SOURCE,
    assert_pipeline,
    assert_same,
    check_plan_keys,
    check_run,
    check_templates,
    harvest,
    runs,
)
from tests.test_experimental.calls import EDGES, STEP

# The operations daskernel.pytorch has kernels for.
_TAGS = {"abs", "real", "imag", "angle", "conj", "detrend", "taper", "dft", "idft"}
_TAGS |= {"pass_filter", "notch_filter"}
_TAGS |= {"flip", "roll", "normalize", "standardize", "radians_to_strain"}
_TAGS |= {"integrate", "hilbert", "envelope", "velocity_to_strain_rate_edgeless"}
_TAGS |= {"differentiate", "velocity_to_strain_rate"}
_TAGS |= {"gaussian_filter", "sobel_filter", "savgol_filter", "wiener_filter"}
_TAGS |= {"whiten", "correlate_shift", "slope_filter"}
_TAGS |= {"phase_weighted_stack", "tau_p", "dispersion_phase_shift"}
_TAGS |= {"stft", "istft"}
_TAGS |= {"fk_rescale", "gauge_response", "local_similarity", "semblance"}
_TAGS |= {"local_slowness", "template_match"}
_assert_pipeline = functools.partial(assert_pipeline, backend="pytorch")
# DASCore's calls which fail on pytorch, and why.
_NOISE = pytest.mark.xfail(
    raises=AssertionError,
    reason="A boolean's analytic signal vanishes: its phase is MKL's rounding",
)
_FAILS = {f"{x}/bool/phase_weighted_stack": _NOISE for x in ("matrix", "sweep")}
_FAILS["calls/istft_bad_detrended"] = pytest.mark.xfail(
    raises=TypeError, reason="DASCore prints a patch's tensor with NumPy, in its error"
)


def _compiles(processor, patch) -> bool:
    """
    Whether pytorch compiles: local slowness and template matching never,
    local similarity only of one neighbour, unlagged.
    """
    if isinstance(processor, LocalSlowness | TemplateMatch):
        return False
    if not isinstance(processor, LocalSimilarity):
        return True
    plan = processor.get_metadata(patch.drop_data())[1]
    return plan["neighbors"] == 1 and not plan["lags"]


def _largest_buffer(pipe, patch) -> int:
    """Return the most elements a buffer of a pipeline's compiled code holds."""
    with torch._inductor.config.patch(force_disable_caches=True):
        _, code = run_and_get_code(_assert_pipeline, pipe, patch)
    shapes = re.findall(r"empty_strided_cpu\(\(([\d, ]*)\)", "\n".join(code))
    return max(math.prod(int(x) for x in y.split(",") if x.strip()) for y in shapes)


def _holds(dtype) -> bool:
    """Whether torch holds a dtype: numbers, but not long double or wide unsigned."""
    dtype = np.dtype(dtype)
    if dtype.kind == "u":
        return dtype.itemsize == 1
    return dtype.kind in "bi" or (dtype.kind in "fc" and np.finfo(dtype).bits <= 64)


@NEEDS_SOURCE
class TestDascoreCalls:
    """Each run in DASCore's calls of an operation with a PyTorch kernel agrees."""

    @pytest.mark.parametrize(
        "name", [pytest.param(x, marks=_FAILS.get(x, ())) for x in harvest("pytorch")]
    )
    def test_call(self, name):
        """On pytorch, eager and piped, as on NumPy: values, dtype and errors."""
        found = runs(name, "pytorch")
        assert found
        for processor, patch, expected in found:
            check_run(processor, patch, expected, "pytorch", _holds, _compiles)

    def test_every_kernel_runs(self):
        """DASCore's calls run every operation daskernel has a kernel for."""
        assert set().union(*harvest("pytorch").values()) == _TAGS


@NEEDS_SOURCE
class TestPlanKeys:
    """Each kernel takes the keys of DASCore's plans, every one optional."""

    def test_kernels_take_plan_keys(self):
        """The keywords are the baseline's keys for the operation, defaulting."""
        check_plan_keys("pytorch", _TAGS)


# Chains of the operations with PyTorch kernels, run on the example patch.
_CHAINS = {
    "filtered": dc.Pipeline().detrend("time").taper(time=0.1).pass_filter(time=(1, 40)),
    "envelope": dc.Pipeline().dft("time").conj().idft().real().abs(),
    "spectrum": dc.Pipeline().taper(time=0.05).dft("time", real=True, output="PSD"),
    "phase": dc.Pipeline().dft("time", real=True).angle(),
    # Odd orders hold a first-order section, padded less.
    "odd": dc.Pipeline()
    .pass_filter(time=(None, 10), corners=3)
    .pass_filter(distance=(0.05, None), corners=5),
    # No radians in the example's units: strain is skipped.
    "signal": dc.Pipeline()
    .radians_to_strain()
    .integrate("distance")
    .envelope("time")
    .roll(time=3, samples=True)
    .standardize("distance"),
    # Boundary modes and even windows DASCore's calls do not use.
    "filters": dc.Pipeline()
    .gaussian_filter(time=2, distance=1, samples=True, mode="mirror")
    .sobel_filter("distance", mode="nearest")
    .savgol_filter(2, time=6, samples=True, mode="wrap")
    .wiener_filter(time=4, distance=3, samples=True)
    .notch_filter(time=60, q=30),
    "spectral": dc.Pipeline()
    .whiten(smooth_size=5, water_level=0.05, time=None)
    .slope_filter(filt=[2e3, 2.2e3, 8e3, 2e4])
    .correlate_shift("time")
    .phase_weighted_stack("distance"),
    # Windows of two dimensions, one zero padded, and back.
    "stft": dc.Pipeline()
    .stft(distance=16, time=64, samples=True, nfft={"time": 100})
    .istft(),
    "spectrogram": dc.Pipeline().stft(time=0.2, detrend=True).abs(),
}


class TestPipelines:
    """A pipeline on pytorch, handed to `run_chain`, equals its steps chained."""

    @pytest.mark.parametrize("dtype", ["float64", "float32"])
    @pytest.mark.parametrize("name", list(_CHAINS))
    def test_chain(self, name, dtype):
        """Compiled as one run, as each step eagerly, and as on NumPy."""
        patch = dc.get_example_patch()
        patch = patch.new(data=np.asarray(patch.data, dtype))
        _assert_pipeline(_CHAINS[name], patch)


class TestStft:
    """Short-time transforms agree with NumPy's where the fit is delicate."""

    def test_two_sample_detrend(self):
        """A line detrended in two-sample windows leaves nothing."""
        patch = dc.get_example_patch()
        line = np.broadcast_to(np.arange(patch.shape[1], dtype=float), patch.shape)
        ramp = patch.new(data=line.copy()).set_backend("pytorch")
        out = ramp.stft(time=2, samples=True, detrend=True, taper_window="boxcar")
        assert np.allclose(np.asarray(out.data), 0, atol=1e-9)


class TestPassFilter:
    """Filtering single precision data agrees with NumPy's."""

    def test_single_offset_removed(self):
        """A highpass takes a constant offset out of float32 data, to zero."""
        patch = dc.get_example_patch()
        offset = patch.new(data=np.full(patch.shape, 4, np.float32))
        _assert_pipeline(dc.Pipeline().pass_filter(time=(0.01, None)), offset)


class TestNormalizeWindow:
    """A windowed norm agrees with NumPy's, NaN left out of each window."""

    @pytest.mark.parametrize("norm", ["l1", "l2", "max"])
    def test_norm(self, norm):
        """Each norm DASCore windows, around scattered NaN."""
        patch = dc.get_example_patch()
        data = np.asarray(patch.data).copy()
        data[np.random.default_rng(0).random(data.shape) < 0.1] = np.nan
        pipe = dc.Pipeline().normalize("time", norm=norm, window=5, samples=True)
        _assert_pipeline(pipe, patch.new(data=data))


class TestEdgeless:
    """Integers by the example's integer gauge divide to float64, as NumPy's."""

    def test_integer_gauge(self):
        """Not torch's float32."""
        patch = dc.get_example_patch().update_attrs(data_type="velocity")
        ints = patch.new(data=np.asarray(patch.data * 100, np.int16))
        _assert_pipeline(dc.Pipeline().velocity_to_strain_rate_edgeless(), ints)


class TestDifferentiate:
    """Differentiating agrees with NumPy's where DASCore's calls do not."""

    def test_single_uneven_ends(self):
        """Float32 ends on uneven coordinates are weighed in double, as NumPy's."""
        col = np.array([1, 1.000001, 1.000002], np.float32)
        coords = {"distance": [0, 0.3, 0.5], "time": [0.0, 1.0]}
        dims = ("distance", "time")
        patch = dc.Patch(data=np.stack([col, col], 1), coords=coords, dims=dims)
        expected = patch.differentiate("distance").data
        out = dc.Pipeline().differentiate("distance")(patch.set_backend("pytorch"))
        # Relative to the derivative, which the data's scale hides.
        assert np.allclose(np.asarray(out.data), expected, rtol=1e-6, atol=0)

    def test_too_short(self):
        """Two samples are too few: a ValueError, as NumPy's."""
        patch = dc.get_example_patch().select(time=(0, 2), samples=True)
        for each in (patch, patch.set_backend("pytorch")):
            with pytest.raises(ValueError, match="too small"):
                each.differentiate("time")

    def test_declined(self):
        """Orders but 2 run DASCore's NumPy kernel, between compiled runs."""
        patch = dc.get_example_patch().update_attrs(data_type="velocity")
        pipe = dc.Pipeline().velocity_to_strain_rate(4, 4).differentiate("time", 4)
        pipe = pipe.differentiate("distance")
        with pytest.warns(UserWarning, match="no torch implementation"):
            _assert_pipeline(pipe, patch)


class TestNormalizeEmpty:
    """A window over no samples gives no samples, as NumPy's."""

    def test_empty(self):
        """An empty selection."""
        patch = dc.get_example_patch(shape=(7, 33)).select(time=(1, 2), relative=True)
        pipe = dc.Pipeline().normalize("time", norm="l2", window=3, samples=True)
        _assert_pipeline(pipe, patch)


class TestGaussianFilter:
    """Integers truncated as scipy leaves them, its sums' rounding included."""

    @pytest.mark.parametrize("sigma", [1, 2])
    def test_flat_integers(self, sigma):
        """Flat int32 data: summed in another order, some would lose one."""
        patch = dc.get_example_patch()
        flat = patch.new(data=np.full(patch.shape, 12345, np.int32))
        pipe = dc.Pipeline().gaussian_filter(time=sigma, samples=True)
        _assert_pipeline(pipe, flat)


class TestSobelFilter:
    """Booleans filtered as scipy's bytes."""

    def test_booleans(self):
        """Compiled with a transpose, whose casts of bytes inductor overflows."""
        patch = dc.get_example_patch()
        flags = patch.new(data=np.asarray(patch.data) > 0)
        pipe = dc.Pipeline().sobel_filter("time", mode="constant", cval=1)
        _assert_pipeline(pipe, flags)


class TestFilterErrors:
    """Filters refuse on pytorch what scipy refuses, where DASCore's calls do not."""

    @pytest.mark.parametrize(
        "call",
        [
            lambda x: x.gaussian_filter(time=1, samples=True, mode="bad"),
            lambda x: x.savgol_filter(1, time=3, samples=True, mode="bad"),
            lambda x: x.savgol_filter(1, time=9, samples=True),
            lambda x: x.notch_filter(time=60, q=30),
        ],
        ids=["gaussian_mode", "savgol_mode", "savgol_window", "notch_short"],
    )
    def test_raises_as_numpy(self, call):
        """Five samples of time: the error NumPy's kernel raises."""
        patch = dc.get_example_patch().select(time=(0, 5), samples=True)
        with pytest.raises(Exception) as error:
            call(patch)
        with pytest.raises(error.type):
            call(patch.set_backend("pytorch"))


class TestSavgolEdges:
    """The fits of the ends agree with scipy's, at high orders and one sample."""

    @pytest.mark.parametrize("polyorder, length", [(8, 51), (0, 1)])
    def test_interp(self, polyorder, length):
        """Ill-conditioned powers, then a window of one sample."""
        pipe = dc.Pipeline().savgol_filter(polyorder, time=length, samples=True)
        _assert_pipeline(pipe, dc.get_example_patch())


class TestWienerNoise:
    """Per-channel noise estimates broadcast, as NumPy's."""

    def test_array(self):
        """A noise estimate for each channel."""
        patch = dc.get_example_patch()
        noise = np.full((patch.shape[0], 1), 0.1)
        pipe = dc.Pipeline().wiener_filter(time=5, samples=True, noise=noise)
        _assert_pipeline(pipe, patch)


class TestDispersion:
    """Dispersion images agree with NumPy's where DASCore's calls do not reach."""

    @pytest.mark.parametrize("normalize", ["phase", None])
    def test_extra_dim(self, normalize):
        """Two shots of a gather, their spectra normalized or not."""
        event = dc.get_example_patch("dispersion_event")
        patch = event.isel(distance=slice(0, 30), time=slice(0, 600))
        patch = patch.append_dims(shot=2)
        patch = patch.new(data=np.asarray(patch.data) * np.array([1.0, -0.5]))
        velocities = np.arange(100, 1500, 50)
        pipe = dc.Pipeline().dispersion_phase_shift(velocities, normalize=normalize)
        _assert_pipeline(pipe, patch)


_SHUFFLED = [5, 0, 12, 3, 7, 1, 9, 2, 11, 4, 8, 6, 10]


class TestTauP:
    """Samples landing on whole indices interpolate as NumPy's, compiled too."""

    @pytest.mark.parametrize("order", [slice(None), slice(None, None, -1), _SHUFFLED])
    def test_ramp(self, order):
        """A ramp read two thirds of a sample later per channel, in any order."""
        data = np.arange(32.0) + np.arange(13)[:, None]
        coords = {"distance": np.arange(13) * 10.0, "time": np.arange(32) * 0.01}
        patch = dc.Patch(data=data, coords=coords, dims=("distance", "time"))
        patch = patch.isel(distance=order)
        _assert_pipeline(dc.Pipeline().tau_p(np.array([1500.0])), patch)


class TestSemblance:
    """Semblance in bounded memory, as NumPy's."""

    def test_blocks(self, monkeypatch):
        """Eagerly, blocks of three of the eight channels."""
        monkeypatch.setattr(_coherence, "_CHUNK", 3 * EDGES.shape[1])
        semblance = Semblance(slowness=[-0.02, 0, 0.005], window=5, samples=True)
        _assert_pipeline(dc.Pipeline(semblance), EDGES)

    def test_complex_fused(self):
        """Compiled, complex data's shifted traces of every slowness are not held."""
        data = np.nan_to_num(np.asarray(EDGES.data))
        patch = EDGES.new(data=data + 1j * data[::-1])
        slowness = np.linspace(-0.02, 0.02, 51)
        pipe = dc.Pipeline(Semblance(slowness=slowness, window=5, samples=True))
        assert _largest_buffer(pipe, patch) < len(slowness) * data.size


class TestLocalSimilarity:
    """Local similarity in memory bounded by the data's, as NumPy's."""

    @pytest.mark.parametrize(
        "options", [{"max_lag": 2}, {"neighbors": 3}], ids=["lags", "neighbors"]
    )
    def test_unrolled_eager(self, options):
        """Lags or neighbours, which inductor would hold at once, run eagerly."""
        similarity = LocalSimilarity(window=5, samples=True, **options)
        pipe = dc.Pipeline(similarity)
        patch = EDGES.set_backend("pytorch")
        misses = patch.backend.cache_info().misses
        assert_same(pipe(patch), pipe(EDGES), EDGES)
        assert patch.backend.cache_info().misses == misses


class TestLocalSlowness:
    """Local slowness in bounded memory, ties broken as NumPy's."""

    def test_blocks(self, monkeypatch):
        """Blocks of three of the eight channels."""
        monkeypatch.setattr(_coherence, "_CHUNK", 3 * EDGES.shape[1])
        slowness = LocalSlowness(slowness=[-0.02, 0, 0.005], window=5, samples=True)
        assert_same(slowness(EDGES.set_backend("pytorch")), slowness(EDGES), EDGES)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_flat(self, dtype):
        """Flat data fit every slowness alike, to roundoff: the one nearest zero."""
        flat = EDGES.new(data=np.full(EDGES.shape, 0.1, dtype))
        call = LocalSlowness(slowness=[-0.003, 0.001, 0.002], window=5, samples=True)
        assert_same(call(flat.set_backend("pytorch")), call(flat), flat)


class TestWhiten:
    """Whitening agrees with NumPy's where DASCore's calls on pytorch do not reach."""

    def test_float64_level(self):
        """The floor takes the smoothed amplitudes' dtype, as NumPy's."""
        patch = dc.get_example_patch()
        single = patch.new(data=np.asarray(patch.data, np.float32))
        pipe = dc.Pipeline().whiten(smooth_size=20.0, water_level=np.float64(0.05))
        _assert_pipeline(pipe, single)

    def test_band(self):
        """A band, planned on NumPy's dtype: DASCore's metadata refuses torch's."""
        patch = dc.get_example_patch()
        whiten = dc.Patch.whiten.__processor__(smooth_size=5, time=(10, 20, 40, 60))
        plan = whiten.get_metadata(patch.drop_data())[1]
        kernel = type(whiten).kernel_for("pytorch", "pytorch")
        data = np.asarray(patch.data)
        got = kernel(whiten, torch.tensor(data), **plan).numpy()
        want = whiten.numpy_kernel(data, **plan)
        np.testing.assert_allclose(
            got, want, rtol=1e-10, atol=1e-10 * np.abs(want).max()
        )


class TestWhitenConstant:
    """A constant trace, as a dead channel, whitens to a spike, as NumPy's."""

    def test_ones(self):
        """Torch's FFT gives some empty bins a phase of pi."""
        patch = dc.get_example_patch(shape=(2, 256))
        _assert_pipeline(dc.Pipeline().whiten(), patch.new(data=np.ones(patch.shape)))


class TestIstft:
    """Windows not as cut go back where their starts say, as NumPy's."""

    @pytest.mark.parametrize(
        "move",
        [lambda x: x.isel(time=slice(2, -3)), lambda x: x.flip("time")],
        ids=["thinned", "reversed"],
    )
    def test_moved_windows(self, move):
        """Some windows dropped, or their order reversed."""
        stack = move(dc.get_example_patch().stft(time=0.2))
        _assert_pipeline(dc.Pipeline().istft(), stack)


class TestTemplateMatch:
    """Template matching, never compiled, of each template's values."""

    def test_templates(self):
        """Templates of one shape and another each give their own scores."""
        check_templates("pytorch", compiled=False)

    def test_median(self):
        """An even count's median is the mean of the middle two, as NumPy's."""
        call = TemplateMatch(template=STEP.isel(time=slice(0, 20)), stack=False)
        assert_same(call(STEP.set_backend("pytorch")), call(STEP), STEP)
