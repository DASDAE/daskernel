"""Conformance of the JAX kernels with DASCore's NumPy kernels; see `harness`."""

from __future__ import annotations

import functools

import dascore as dc
import jax
import numpy as np
import pytest

from daskernel.experimental import LocalSimilarity, LocalSlowness, TemplateMatch
from tests.harness import (
    NEEDS_SOURCE,
    assert_pipeline,
    check_plan_keys,
    check_run,
    check_templates,
    harvest,
    runs,
)
from tests.test_experimental.calls import EDGES, STEP

# The operations daskernel.jax has kernels for.
_TAGS = {"abs", "real", "imag", "angle", "conj", "detrend", "taper"}
_TAGS |= {"pass_filter", "dft", "idft"}
_TAGS |= {"flip", "roll", "normalize", "standardize", "radians_to_strain"}
_TAGS |= {"differentiate", "integrate", "hilbert", "envelope"}
_TAGS |= {"velocity_to_strain_rate", "velocity_to_strain_rate_edgeless"}
_TAGS |= {"gaussian_filter", "sobel_filter", "savgol_filter", "wiener_filter"}
_TAGS |= {"notch_filter", "whiten", "correlate_shift", "slope_filter"}
_TAGS |= {"phase_weighted_stack", "tau_p", "dispersion_phase_shift"}
_TAGS |= {"stft", "istft"}
_TAGS |= {"fk_rescale", "gauge_response", "local_similarity", "semblance"}
_TAGS |= {"local_slowness", "template_match"}
_assert_pipeline = functools.partial(assert_pipeline, backend="jax")


def _holds(dtype) -> bool:
    """Whether JAX has arrays of a dtype: numbers, but not long double."""
    dtype = np.dtype(dtype)
    return dtype.kind in "biu" or (dtype.kind in "fc" and np.finfo(dtype).bits <= 64)


@NEEDS_SOURCE
class TestDascoreCalls:
    """Each run in DASCore's calls of an operation with a JAX kernel agrees."""

    @pytest.mark.parametrize("name", list(harvest("jax")))
    def test_call(self, name):
        """On jax, eager and piped, as on NumPy: values, dtype and errors."""
        found = runs(name, "jax")
        assert found
        for processor, patch, expected in found:
            check_run(processor, patch, expected, "jax", _holds)

    def test_every_kernel_runs(self):
        """DASCore's calls run every operation daskernel has a kernel for."""
        assert set().union(*harvest("jax").values()) == _TAGS


@NEEDS_SOURCE
class TestPlanKeys:
    """Each kernel takes the keys of DASCore's plans, every one optional."""

    def test_kernels_take_plan_keys(self):
        """The keywords are the baseline's keys for the operation, defaulting."""
        check_plan_keys("jax", _TAGS)


# Chains of the operations with JAX kernels, run on the example patch.
_CHAINS = {
    "filtered": dc.Pipeline().detrend("time").taper(time=0.1).pass_filter(time=(1, 40)),
    "envelope": dc.Pipeline().dft("time").conj().idft().real().abs(),
    "spectrum": dc.Pipeline().taper(time=0.05).dft("time", real=True, output="PSD"),
    "phase": dc.Pipeline().dft(("distance", "time"), real="time").angle(),
    # Odd orders hold a first-order section, padded less.
    "odd": dc.Pipeline()
    .pass_filter(time=(None, 10), corners=3)
    .pass_filter(distance=(0.05, None), corners=5),
    "signal": dc.Pipeline()
    .differentiate("time")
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
    .whiten(smooth_size=5, water_level=0.05, time=(10, 50))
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
    """A pipeline on jax, handed to `run_chain`, equals its steps chained."""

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
        ramp = patch.new(data=line.copy()).set_backend("jax")
        out = ramp.stft(time=2, samples=True, detrend=True, taper_window="boxcar")
        assert np.allclose(np.asarray(out.data), 0, atol=1e-9)


class TestPassFilter:
    """Filtering single precision data agrees with NumPy's."""

    def test_single_offset_removed(self):
        """A highpass takes a constant offset out of float32 data, to zero."""
        patch = dc.get_example_patch()
        offset = patch.new(data=np.full(patch.shape, 4, np.float32))
        _assert_pipeline(dc.Pipeline().pass_filter(time=(0.01, None)), offset)


class TestDetrend:
    """Detrending agrees with DASCore's NumPy kernel where the fit is delicate."""

    @pytest.fixture()
    def pair(self):
        """The example patch cut to two samples of time."""
        return dc.get_example_patch().select(time=(0, 2), samples=True)

    def test_one_sample_flat(self, pair):
        """With no NaN, scipy's fit of one sample leaves zeros."""
        patch = pair.select(time=(0, 1), samples=True)
        _assert_pipeline(dc.Pipeline().detrend("time"), patch)

    def test_one_valid_sample_nan(self, pair):
        """With NaN, one valid sample is too few for DASCore's fit: NaN."""
        data = np.asarray(pair.data).copy()
        data[:, 1] = np.nan
        _assert_pipeline(dc.Pipeline().detrend("time"), pair.new(data=data))

    @pytest.mark.parametrize("dim", ["time", "distance"])
    @pytest.mark.parametrize("kind", ["linear", "constant"])
    def test_scattered_nan(self, dim, kind):
        """NaN samples are left out of each trace's fit, along either axis."""
        patch = dc.get_example_patch()
        data = np.asarray(patch.data).copy()
        data[np.random.default_rng(0).random(data.shape) < 0.1] = np.nan
        _assert_pipeline(dc.Pipeline().detrend(dim, type=kind), patch.new(data=data))

    @pytest.mark.parametrize(
        "trace", [[30000, 30000, 30016], [30000, np.nan, 30016]], ids=["finite", "nan"]
    )
    def test_half_mean(self, trace):
        """A float16 mean is subtracted as NumPy does: in float16, unless NaN."""
        patch = dc.get_example_patch().select(time=(0, 3), samples=True)
        data = np.broadcast_to(np.array(trace, np.float16), patch.shape)
        half = patch.new(data=np.array(data))
        pipe = dc.Pipeline().detrend("time", type="constant")
        expected = np.asarray(pipe(half).data)
        on_jax = half.set_backend("jax")
        for out in (pipe(on_jax), on_jax.detrend("time", type="constant")):
            np.testing.assert_array_equal(np.asarray(out.data), expected)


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


class TestDifferentiate:
    """Differentiating agrees with NumPy's where DASCore's calls do not."""

    def test_too_short(self):
        """Two samples, by a step, are too few: a ValueError, as NumPy's."""
        patch = dc.get_example_patch().select(time=(0, 2), samples=True)
        for each in (patch, patch.set_backend("jax")):
            with pytest.raises(ValueError, match="too small"):
                each.differentiate("time")

    def test_declined(self):
        """Orders but 2 run DASCore's NumPy kernel, between compiled runs."""
        patch = dc.get_example_patch().update_attrs(data_type="velocity")
        pipe = dc.Pipeline().velocity_to_strain_rate(4, 4).differentiate("time", 4)
        pipe = pipe.differentiate("distance")
        with pytest.warns(UserWarning, match="no jax implementation"):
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


class TestFilterErrors:
    """Filters refuse on jax what scipy refuses, where DASCore's calls do not."""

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
            call(patch.set_backend("jax"))


class TestSavgolEdges:
    """The fits of the ends agree with scipy's, at high orders and one sample."""

    @pytest.mark.parametrize("polyorder, length", [(8, 51), (0, 1)])
    def test_interp(self, polyorder, length):
        """Ill-conditioned powers, then a window of one sample."""
        pipe = dc.Pipeline().savgol_filter(polyorder, time=length, samples=True)
        _assert_pipeline(pipe, dc.get_example_patch())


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


class TestWhiten:
    """Single precision stays single with a NumPy water level."""

    def test_float64_level(self):
        """The floor takes the smoothed amplitudes' dtype, as NumPy's."""
        patch = dc.get_example_patch()
        single = patch.new(data=np.asarray(patch.data, np.float32))
        pipe = dc.Pipeline().whiten(smooth_size=20.0, water_level=np.float64(0.05))
        _assert_pipeline(pipe, single)


class TestEdgeless:
    """Integers by the example's integer gauge divide to float64, as NumPy's."""

    def test_integer_gauge(self):
        """Not JAX's float32."""
        patch = dc.get_example_patch().update_attrs(data_type="velocity")
        ints = patch.new(data=np.asarray(patch.data * 100, np.int16))
        _assert_pipeline(dc.Pipeline().velocity_to_strain_rate_edgeless(), ints)


class TestNormalizeEmpty:
    """A window over no samples gives no samples, as NumPy's."""

    def test_empty(self):
        """An empty selection."""
        patch = dc.get_example_patch(shape=(7, 33)).select(time=(1, 2), relative=True)
        pipe = dc.Pipeline().normalize("time", norm="l2", window=3, samples=True)
        _assert_pipeline(pipe, patch)


class TestWienerNoise:
    """Per-channel noise estimates broadcast, as NumPy's."""

    def test_array(self):
        """A noise estimate for each channel."""
        patch = dc.get_example_patch()
        noise = np.full((patch.shape[0], 1), 0.1)
        pipe = dc.Pipeline().wiener_filter(time=5, samples=True, noise=noise)
        _assert_pipeline(pipe, patch)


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


def _temporaries(kind, patch, **options) -> int:
    """Return the bytes of temporaries an operation's kernel, compiled, holds."""
    processor = kind(**options)
    plan = processor.get_metadata(patch.drop_data())[1]
    kernel = kind.kernel_for("jax", "jax")
    run = jax.jit(lambda x: kernel(processor, x, **plan))
    compiled = run.lower(np.asarray(patch.data)).compile()
    return compiled.memory_analysis().temp_size_in_bytes


class TestLocalSimilarity:
    """Local similarity's temporaries are bounded by the data's."""

    def test_neighbors_memory(self):
        """Eight neighbours each side need no more than one."""
        patch = dc.get_example_patch(shape=(20, 200))
        size = functools.partial(
            _temporaries, LocalSimilarity, patch, window=5, max_lag=1, samples=True
        )
        assert size(neighbors=8) <= 1.2 * size(neighbors=1)


class TestLocalSlowness:
    """Local slowness's temporaries are bounded by a block of channels."""

    def test_memory(self):
        """Neither the grid nor the neighbours add any, nor data past a block."""
        patch = dc.get_example_patch()
        size = functools.partial(_temporaries, LocalSlowness, patch, window=5)
        least = size(slowness=[0, 1e-3], neighbors=1, samples=True)
        grid = np.linspace(-1e-3, 1e-3, 41)
        assert size(slowness=grid, neighbors=10, samples=True) <= 1.2 * least
        assert least < np.asarray(patch.data).nbytes

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_flat(self, dtype):
        """Flat data fit every slowness alike, to roundoff: the one nearest zero."""
        flat = EDGES.new(data=np.full(EDGES.shape, 0.1, dtype))
        call = LocalSlowness(slowness=[-0.003, 0.001, 0.002], window=5, samples=True)
        _assert_pipeline(dc.Pipeline(call), flat)


class TestTemplateMatch:
    """Template matching compiled once per template shape, in bounded memory."""

    def test_templates(self):
        """Another template of the shape runs the compiled chain, with its values."""
        check_templates("jax", compiled=True)

    def test_median(self):
        """An even count's median is the mean of the middle two, as NumPy's."""
        call = TemplateMatch(template=STEP.isel(time=slice(0, 20)), stack=False)
        _assert_pipeline(dc.Pipeline(call), STEP)

    def test_memory(self):
        """A template on every channel needs no more than one on a block's 32."""
        patch = dc.get_example_patch()
        size = functools.partial(_temporaries, TemplateMatch, patch)
        cut = functools.partial(patch.isel, time=slice(100, 150))
        block = size(template=cut(distance=slice(0, 32)))
        assert size(template=cut(), stack=False) <= 1.2 * block
