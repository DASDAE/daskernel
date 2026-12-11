"""
Conformance of the JAX kernels with DASCore's NumPy kernels.

DASCore's own calls are run: those `scripts/differential_check.py` compares
across versions, and the dtype sweep of `tests/test_core/test_processor.py`.
Each run of an operation daskernel has a kernel for is run again on the jax
backend, eagerly and as a pipeline, and compared with NumPy's. The calls are
read from the checkout DASCore is installed from, editable.
"""

from __future__ import annotations

import ast
import functools
import inspect
import runpy
import warnings
from contextlib import contextmanager, suppress
from pathlib import Path

import dascore as dc
import numpy as np
import pytest
from dascore.exceptions import ParameterError

import daskernel.jax

# The checkout DASCore is installed from, editable, whose calls are run.
_SOURCE = Path(dc.__file__).parents[1]
_HAS_SOURCE = (_SOURCE / "scripts").is_dir()
_NEEDS_SOURCE = pytest.mark.skipif(
    not _HAS_SOURCE,
    reason="DASCore is not installed from a checkout, whose calls are run on jax.",
)
# What the sweep's tables are read from, without running the rest of it.
_SWEEP_NAMES = {"_DTYPES", "_MORE_CALLS", "_as_dtype"}
# The operations daskernel.jax has kernels for.
_TAGS = {"abs", "real", "imag", "angle", "conj", "detrend", "taper"}
_TAGS |= {"pass_filter", "dft", "idft"}
_TAGS |= {"flip", "roll", "normalize", "standardize", "radians_to_strain"}
_TAGS |= {"differentiate", "integrate", "hilbert", "envelope"}
_TAGS |= {"velocity_to_strain_rate", "velocity_to_strain_rate_edgeless"}
_TAGS |= {"gaussian_filter", "sobel_filter", "savgol_filter", "wiener_filter"}
_TAGS |= {"notch_filter", "whiten", "correlate_shift", "slope_filter"}
_TAGS |= {"phase_weighted_stack", "tau_p", "dispersion_phase_shift"}
# By the precision of the result, relative to the largest value; dB
# spectra of single precision data lose most, far below their peak.
_TOLERANCE = {16: 4e-3, 32: 1e-4, 64: 1e-10}


def _processor(tag: str):
    """Return the class of a patch method's operation."""
    return getattr(dc.Patch, tag).__processor__


def _ours(kind) -> bool:
    """Whether daskernel.jax has the kernel of a class of operation."""
    kernel = kind.kernel_for("jax", daskernel.jax.JaxBackend.name)
    return getattr(kernel, "__module__", "").startswith("daskernel.jax")


def _holds(dtype) -> bool:
    """Whether JAX has arrays of a dtype: numbers, but not long double."""
    dtype = np.dtype(dtype)
    return dtype.kind in "biu" or (dtype.kind in "fc" and np.finfo(dtype).bits <= 64)


def _definitions(path: Path, names: set[str]) -> dict:
    """Return the module-level names of a file, run without the rest of it."""
    tree = ast.parse(path.read_text("utf-8"))
    nodes = []
    for node in tree.body:
        named = getattr(node, "name", None) or getattr(node, "targets", [None])[0]
        if getattr(named, "id", named) in names:
            nodes.append(node)
    namespace = {"np": np, "dc": dc}
    exec(compile(ast.Module(nodes, []), str(path), "exec"), namespace)
    return namespace


@functools.cache
def _tables() -> tuple[dict, dict]:
    """Return DASCore's differential check script, and the sweep's tables."""
    check = runpy.run_path(str(_SOURCE / "scripts" / "differential_check.py"))
    path = _SOURCE / "tests" / "test_core" / "test_processor.py"
    return check, _definitions(path, _SWEEP_NAMES)


@functools.cache
def _calls() -> dict:
    """Return DASCore's calls, by name, as functions of nothing."""
    check, sweep = _tables()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calls = {f"calls/{k}": v for k, v in check["get_calls"]().items()}
    calls |= check["get_matrix_calls"]()
    # The dtype sweep: every call on every dtype, as DASCore's test runs it.
    square = check["make_arrays"]()["float64"]
    longer = dc.get_example_patch(shape=(10, 200))
    for dtype in sweep["_DTYPES"]:
        matrix = check["_matrix_patch"](sweep["_as_dtype"](square, dtype))
        data = sweep["_as_dtype"](np.asarray(longer.data), dtype)
        other = longer.new(data=data)
        for name, call in check["MATRIX_CALLS"].items():
            calls[f"sweep/{dtype}/{name}"] = functools.partial(call, matrix)
        for number, call in enumerate(sweep["_MORE_CALLS"]):
            calls[f"sweep/{dtype}/more_{number}"] = functools.partial(call, other)
    return calls


@contextmanager
def _recording():
    """
    Note each run, on NumPy data, of an operation daskernel has a kernel for:
    the operation, its patch, and what it gave or raised.

    Observed, not steered, as DASCore's dtype sweep observes its runs.
    """
    found = []
    run = dc.PatchProcessor.run

    def noted(processor, patch) -> bool:
        numpy = isinstance(patch, dc.Patch) and isinstance(patch.data, np.ndarray)
        return numpy and _ours(type(processor))

    def recorded(self, patch):
        try:
            out = run(self, patch)
        except Exception as error:
            if noted(self, patch):
                found.append((self, patch, error))
            raise
        if noted(self, patch) and isinstance(out, dc.Patch):
            found.append((self, patch, out))
        return out

    with pytest.MonkeyPatch.context() as context, warnings.catch_warnings():
        context.setattr(dc.PatchProcessor, "run", recorded)
        warnings.simplefilter("ignore")
        yield found


def _runs(name: str) -> list:
    """Return the noted runs of one of DASCore's calls."""
    with _recording() as found, suppress(Exception):
        _calls()[name]()
    # A window takes its operation by capturing it, which runs nothing and
    # hands the patch back, as an operation which changes nothing does too.
    return [x for x in found if x[2] is not x[1] or x[0](x[1]) is x[1]]


@functools.cache
def _harvest() -> dict[str, set[str]]:
    """Return the calls which run an operation daskernel has, and which ones."""
    if not _HAS_SOURCE:
        return {}
    runs = {name: {type(x).name for x, *_ in _runs(name)} for name in _calls()}
    return {name: tags for name, tags in runs.items() if tags}


def _largest(*patches) -> float:
    """Return the largest finite magnitude the patches hold, or one if none."""
    values = [np.abs(np.asarray(x.data, np.complex128)).ravel() for x in patches]
    values = np.concatenate(values)
    return float(values[np.isfinite(values)].max(initial=0)) or 1.0


def _assert_same(actual, expected, given):
    """
    Assert two patches hold the same dims, dtype, and values to precision.

    The precision is relative to the largest value of the result or of the
    patch it was computed from, since one is near zero where the other is
    not, as after a detrend. Where NumPy's values are infinite or NaN, so
    must the others be, though not alike: which an FFT makes of an infinity
    depends on its algorithm.
    """
    assert actual.dims == expected.dims
    got, want = np.asarray(actual.data), np.asarray(expected.data)
    assert got.shape == want.shape
    assert got.dtype.newbyteorder("=") == want.dtype.newbyteorder("=")
    if want.dtype.kind not in "fc":
        np.testing.assert_array_equal(got, want)
        return
    finite = np.isfinite(want)
    np.testing.assert_array_equal(np.isfinite(got), finite)
    got, want = got[finite], want[finite]
    bits = np.finfo(want.dtype).bits
    # NumPy's FFTs take half precision data in single, whatever the result.
    if given.dtype.char == "e":
        bits = min(bits, 32)
    tolerance = _TOLERANCE[bits]
    scale = _largest(expected, given)
    np.testing.assert_allclose(got, want, rtol=tolerance, atol=tolerance * scale)


def _numpy_run(processor, patch):
    """Return what an operation gives, or raises, on NumPy data."""
    try:
        return processor(patch)
    except Exception as error:
        return error


def _check_run(processor, patch, expected):
    """Assert a run on jax gives what it gave on NumPy, eagerly and piped."""
    if not _holds(patch.dtype):
        with pytest.raises(ParameterError):
            patch.set_backend("jax")
        return
    on_jax = patch.set_backend("jax")
    if not patch.dtype.isnative:
        # On jax they are held in native order, as the same values; compared
        # with NumPy's run on those, since scipy's FFT refuses big-endian halves.
        native = np.asarray(patch.data).astype(patch.dtype.newbyteorder("="))
        expected = _numpy_run(processor, patch.new(data=native))
    if isinstance(expected, Exception):
        with pytest.raises(type(expected)):
            processor(on_jax)
        return
    eager = processor(on_jax)
    _assert_same(eager, expected, patch)
    # As the metadata of the patch on jax state it.
    pipe = dc.Pipeline(processor)
    assert eager.dtype == pipe(on_jax.drop_data()).dtype
    _assert_same(pipe(on_jax), eager, patch)
    # findiff's orders run on NumPy, uncompiled.
    if getattr(processor, "order", 2) == 2:
        _assert_compiled(pipe, on_jax)


def _assert_compiled(pipe: dc.Pipeline, patch: dc.Patch):
    """Assert a pipeline of one run was compiled and kept: run again, it is reused."""
    hits = patch.backend.cache_info().hits
    pipe(patch)
    assert patch.backend.cache_info().hits == hits + 1


@_NEEDS_SOURCE
class TestDascoreCalls:
    """Each run in DASCore's calls of an operation with a JAX kernel agrees."""

    @pytest.mark.parametrize("name", list(_harvest()))
    def test_call(self, name):
        """On jax, eager and piped, as on NumPy: values, dtype and errors."""
        runs = _runs(name)
        assert runs
        for processor, patch, expected in runs:
            _check_run(processor, patch, expected)

    def test_every_kernel_runs(self):
        """DASCore's calls run every operation daskernel has a kernel for."""
        assert set().union(*_harvest().values()) == _TAGS


@_NEEDS_SOURCE
class TestPlanKeys:
    """Each kernel takes the keys of DASCore's plans, every one optional."""

    def test_kernels_take_plan_keys(self):
        """The keywords are the baseline's keys for the operation, defaulting."""
        path = _SOURCE / "scripts" / "_baselines" / "plans.tsv"
        rows = [x.split("\t") for x in path.read_text("utf-8").splitlines()]
        plans = {row[0]: set(row[1:]) for row in rows}
        ours = {x for x in plans if hasattr(dc.Patch, x) and _ours(_processor(x))}
        assert ours == _TAGS
        for tag in ours:
            kernel = _processor(tag).kernel_for("jax", "jax")
            keywords = list(inspect.signature(kernel).parameters.values())[2:]
            assert {x.name for x in keywords} == plans[tag]
            assert all(x.kind is x.KEYWORD_ONLY for x in keywords)
            assert all(x.default is None for x in keywords)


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
}


def _assert_pipeline(pipe: dc.Pipeline, patch: dc.Patch):
    """Assert a pipeline on jax gives what its steps give one at a time."""
    on_jax = patch.set_backend("jax")
    piped = pipe(on_jax)
    _assert_same(piped, functools.reduce(lambda x, y: y(x), pipe.steps, on_jax), patch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _assert_same(piped, pipe(patch), patch)
    _assert_compiled(pipe, on_jax)


class TestPipelines:
    """A pipeline on jax, handed to `run_chain`, equals its steps chained."""

    @pytest.mark.parametrize("dtype", ["float64", "float32"])
    @pytest.mark.parametrize("name", list(_CHAINS))
    def test_chain(self, name, dtype):
        """Compiled as one run, as each step eagerly, and as on NumPy."""
        patch = dc.get_example_patch()
        patch = patch.new(data=np.asarray(patch.data, dtype))
        _assert_pipeline(_CHAINS[name], patch)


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
    """Differentiating agrees with NumPy's `gradient` where DASCore's calls do not."""

    def test_too_short(self):
        """Two samples, by a step, are too few: a ValueError, as NumPy's."""
        patch = dc.get_example_patch().select(time=(0, 2), samples=True)
        for each in (patch, patch.set_backend("jax")):
            with pytest.raises(ValueError, match="too small"):
                each.differentiate("time")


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


class TestTauP:
    """Samples landing on whole indices interpolate as NumPy's, compiled too."""

    def test_ramp(self):
        """A ramp read two thirds of a sample later per channel: exact sums."""
        data = np.tile(np.arange(32.0), (13, 1))
        coords = {"distance": np.arange(13) * 10.0, "time": np.arange(32) * 0.01}
        patch = dc.Patch(data=data, coords=coords, dims=("distance", "time"))
        _assert_pipeline(dc.Pipeline().tau_p(np.array([1500.0])), patch)


class TestWhiten:
    """Single precision stays single with a NumPy water level."""

    def test_float64_level(self):
        """The floor takes the smoothed amplitudes' dtype, as NumPy's."""
        patch = dc.get_example_patch()
        single = patch.new(data=np.asarray(patch.data, np.float32))
        pipe = dc.Pipeline().whiten(smooth_size=20.0, water_level=np.float64(0.05))
        _assert_pipeline(pipe, single)
