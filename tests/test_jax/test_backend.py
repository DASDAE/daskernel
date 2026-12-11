"""Tests for the jax backend: its arrays, and the runs it compiles."""

from __future__ import annotations

import functools
import subprocess
import sys
import textwrap
from typing import Any

import dascore as dc
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from dascore.exceptions import ParameterError, PatchError
from dascore.extensions import LazyBackend, register_kernel

from daskernel.jax import JaxBackend, _backend, _kernels


def _one_at_a_time(pipe: dc.Pipeline, patch: dc.Patch) -> dc.Patch:
    """Return a patch run through a pipeline's steps, chained eagerly."""
    return functools.reduce(lambda out, step: step(out), pipe.steps, patch)


def _assert_close(actual: dc.Patch, expected: dc.Patch):
    """Assert two patches hold the same dtype and nearly the same values."""
    got, want = np.asarray(actual.data), np.asarray(expected.data)
    assert got.dtype == want.dtype
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-10 * np.abs(want).max())


def _ours(kernel):
    """Return a test's kernel counted as one of daskernel's, so it is compiled."""
    kernel.__module__ = _kernels.__name__
    return kernel


class _Unkeyed(dc.PatchProcessor):
    """Double the data, holding an object which gives the operation no id."""

    name = None
    other: Any = None

    def get_dtype(self, dtype):
        """Keep the dtype."""
        return dtype


@register_kernel(_Unkeyed, "jax")
@_ours
def _unkeyed(processor, data):
    """Return the data doubled."""
    return data + data


class _Narrowing(dc.PatchProcessor):
    """State the data's dtype, while the JAX kernel makes float32."""

    name = None

    def get_dtype(self, dtype):
        """Keep the dtype, which the kernel does not."""
        return dtype


@register_kernel(_Narrowing, "jax")
@_ours
def _narrowing(processor, data):
    """Return the data as float32, against the dtype the metadata state."""
    return data.astype(jnp.float32)


@pytest.fixture(scope="module")
def patch():
    """The example patch, on NumPy."""
    return dc.get_example_patch()


@pytest.fixture()
def backend(monkeypatch):
    """A jax backend, with no compiled runs yet and three kept at most."""
    monkeypatch.setattr(_backend._COMPILER, "_maxsize", 3)
    out = JaxBackend()
    out.cache_clear()
    return out


class TestFromArray:
    """The backend holds data as JAX arrays of their own dtype."""

    @pytest.mark.parametrize("dtype", ["float64", "int64", "uint64", "complex128"])
    def test_keeps_64_bits(self, dtype):
        """64-bit data stay 64-bit, though JAX narrows them by default."""
        out = JaxBackend().from_array(np.ones(3, dtype))
        assert isinstance(out, jax.Array)
        assert out.dtype == np.dtype(dtype)

    def test_big_endian_held_native(self):
        """Big-endian data are held in native order, with the same values."""
        data = np.arange(4, dtype=">f4")
        out = JaxBackend().from_array(data)
        assert out.dtype == np.float32
        np.testing.assert_array_equal(np.asarray(out), data)

    def test_long_double_refused(self):
        """A dtype JAX has no arrays of is refused rather than narrowed."""
        with pytest.raises(ParameterError, match="no arrays of dtype"):
            JaxBackend().from_array(np.ones(3, np.longdouble))

    def test_own_array_as_is(self):
        """A JAX array is handed back as it is."""
        data = jnp.ones(3)
        assert JaxBackend().from_array(data) is data


class TestPrecision:
    """Precision follows the data's dtype, as on NumPy."""

    pipe = dc.Pipeline().detrend("time").taper(time=0.1).pass_filter(time=(1, 40)).abs()

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_kept(self, patch, dtype):
        """Single stays single and double stays double, piped and eagerly."""
        on_jax = patch.new(data=np.asarray(patch.data, dtype)).set_backend("jax")
        for out in (self.pipe(on_jax), _one_at_a_time(self.pipe, on_jax)):
            assert out.data.dtype == dtype

    @pytest.mark.filterwarnings("ignore:median_filter has no jax")
    @pytest.mark.parametrize(
        "pipe",
        [
            dc.Pipeline().normalize("time"),
            dc.Pipeline().median_filter(time=5, samples=True),
        ],
        ids=["dascore", "numpy"],
    )
    def test_other_kernels(self, patch, pipe):
        """DASCore's own kernels, and steps through NumPy, give NumPy's float64."""
        on_jax = patch.set_backend("jax")
        expected = pipe(patch)
        for out in (pipe(on_jax), _one_at_a_time(pipe, on_jax)):
            _assert_close(out, expected)


class TestRunChain:
    """Runs of daskernel's kernels are compiled, kept, and agree with eager ones."""

    pipe = dc.Pipeline().detrend("time").taper(time=0.1).abs()

    def test_compiled_and_reused(self, patch, backend):
        """The run is compiled once; a patch of the same shape and dtype reuses it."""
        first = patch.set_backend(backend)
        second = patch.new(data=np.asarray(patch.data) * 2).set_backend(backend)
        self.pipe(first)
        out = self.pipe(second)
        assert backend.cache_info() == (1, 1, 3, 1)
        _assert_close(out, _one_at_a_time(self.pipe, second))

    def test_no_reuse_other_shape(self, patch, backend):
        """A patch of another shape compiles its own."""
        self.pipe(patch.set_backend(backend))
        self.pipe(patch.select(time=(0, 100), samples=True).set_backend(backend))
        assert backend.cache_info()[:2] == (0, 2)

    def test_no_reuse_other_dtype(self, patch, backend):
        """A patch of another dtype compiles its own."""
        single = patch.new(data=np.asarray(patch.data, np.float32))
        self.pipe(patch.set_backend(backend))
        self.pipe(single.set_backend(backend))
        assert backend.cache_info()[:2] == (0, 2)

    def test_least_recently_used_forgotten(self, patch, backend):
        """Once the cache is full, the run used least recently is forgotten."""
        cuts = [
            patch.select(time=(0, x), samples=True).set_backend(backend)
            for x in (50, 60, 70, 80)
        ]
        # The first is used again before the fourth, so the second goes.
        for cut in (*cuts[:3], cuts[0], cuts[3]):
            self.pipe(cut)
        assert backend.cache_info() == (1, 4, 3, 3)
        self.pipe(cuts[0])
        self.pipe(cuts[1])
        assert backend.cache_info()[:2] == (2, 5)

    def test_backends_share(self, patch, backend):
        """Every jax backend shares the runs, as one a string makes anew."""
        self.pipe(patch.set_backend(backend))
        self.pipe(patch.set_backend("jax"))
        assert backend.cache_info()[:2] == (1, 1)

    @pytest.mark.filterwarnings("ignore:decimate has no jax")
    @pytest.mark.parametrize("place", [0, 1, 2])
    def test_dascore_kernels_run_as_they_are(self, patch, backend, place):
        """DASCore's own kernels, as decimate's, run between compiled runs."""
        steps = [dc.Pipeline().detrend("time"), dc.Pipeline().abs()]
        steps.insert(place, dc.Pipeline().decimate(time=2))
        pipe = dc.Pipeline(*steps)
        _assert_close(pipe(patch.set_backend(backend)), pipe(patch))
        # In the middle, it splits the run in two.
        assert backend.cache_info().misses == (2 if place == 1 else 1)

    @pytest.mark.filterwarnings("ignore:No id could be derived")
    def test_unkeyed_step_not_compiled(self, patch, backend):
        """A step with no key runs as it is, those either side compiled."""
        pipe = dc.Pipeline().detrend("time").pipe(_Unkeyed(other=object())).abs()
        on_jax = patch.set_backend(backend)
        _assert_close(pipe(on_jax), _one_at_a_time(pipe, on_jax))
        assert backend.cache_info()[1:] == (2, 3, 2)

    def test_other_dtype_refused(self, patch, backend):
        """A kernel making another dtype than the metadata state is refused."""
        pipe = dc.Pipeline().abs().pipe(_Narrowing())
        with pytest.raises(PatchError, match="metadata stated"):
            pipe(patch.set_backend(backend))
        assert backend.cache_info().currsize == 0

    def test_lazy_patch(self, patch, backend, tmp_path):
        """A lazy patch read from a file computes its chain on the backend."""
        path = tmp_path / "patch.h5"
        patch.io.write(path, "dasdae")
        lazy = dc.spool(path).set_backend(LazyBackend(compute=backend))
        out = lazy[0].pass_filter(time=(None, 10)).abs().load()
        expected = dc.spool(path)[0].pass_filter(time=(None, 10)).abs()
        assert isinstance(out.data, jax.Array)
        _assert_close(out, expected)
        assert backend.cache_info().misses == 1


class TestPassFilterPadding:
    """A zero-phase filter pads as scipy does, compiled or not."""

    @pytest.fixture()
    def short(self, patch):
        """The example patch cut to 14 samples of time."""
        return patch.select(time=(0, 14), samples=True)

    def test_padding_found_when_run(self, short, backend):
        """Too short to pad a traced filter, it runs eagerly and is not kept."""
        # Three corners make one first-order section, so scipy pads 12.
        pipe = dc.Pipeline().pass_filter(time=(None, 10), corners=3)
        _assert_close(pipe(short.set_backend(backend)), pipe(short))
        assert backend.cache_info().currsize == 0

    def test_too_short_raises(self, short):
        """Shorter than scipy's padding, it raises as scipy does."""
        with pytest.raises(ValueError, match="padlen"):
            short.set_backend("jax").pass_filter(time=(None, 10))


class TestEntryPoint:
    """DASCore finds the backend by name, with no import of daskernel."""

    script = textwrap.dedent(
        """
        import sys
        import jax
        import numpy as np
        import dascore as dc

        assert "daskernel" not in sys.modules
        assert not jax.config.jax_enable_x64
        patch = dc.get_example_patch().set_backend("jax")
        assert type(patch.backend).__module__ == "daskernel.jax._backend"
        # The backend turns on JAX's 64-bit mode for the process.
        assert jax.config.jax_enable_x64
        processor = type(patch).detrend.__processor__
        kernel = processor.kernel_for("jax", "jax")
        assert kernel.__module__ == "daskernel.jax._kernels"
        out = patch.detrend("time")
        assert type(out.data).__module__.startswith("jax")
        assert out.dtype == np.float64

        path = sys.argv[1]
        dc.get_example_patch().io.write(path, "dasdae")
        lazy = dc.spool(path).set_backend("lazy[jax]")[0]
        loaded = lazy.pass_filter(time=(None, 10)).abs().load()
        assert loaded.backend.name == "jax"
        expected = dc.spool(path)[0].pass_filter(time=(None, 10)).abs()
        assert np.allclose(np.asarray(loaded.data), expected.data)
        """
    )

    def test_set_backend_by_name(self, tmp_path):
        """A fresh process gets daskernel's backend and kernels by name alone."""
        path = tmp_path / "patch.h5"
        cmd = [sys.executable, "-c", self.script, str(path)]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr
