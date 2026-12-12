"""Tests for the pytorch backend: its tensors, and the runs it compiles."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import warnings

import dascore as dc
import numpy as np
import pytest
import torch
from dascore.exceptions import ParameterError, PatchError
from dascore.extensions import LazyBackend, register_kernel

from daskernel.pytorch import TorchBackend, _backend, _kernels
from tests.harness import Narrowing, assert_close, one_at_a_time


def _ours(kernel):
    """Return a test's kernel counted as one of daskernel's, so it is compiled."""
    kernel.__module__ = _kernels.__name__
    return kernel


class _Branching(dc.PatchProcessor):
    """Add one to data summing above zero, else take one: a branch on the data."""

    name = None

    def get_dtype(self, dtype):
        """Keep the dtype."""
        return dtype


@register_kernel(_Branching, "pytorch")
@_ours
def _branching(processor, data):
    """Return the data plus one if their sum is positive, else less one."""
    return data + 1 if data.sum() > 0 else data - 1


@register_kernel(Narrowing, "pytorch")
@_ours
def _narrowing(processor, data):
    """Return the data as float32, against the dtype the metadata state."""
    return data.to(torch.float32)


@pytest.fixture(scope="module")
def patch():
    """The example patch, on NumPy."""
    return dc.get_example_patch()


@pytest.fixture()
def backend(monkeypatch):
    """A pytorch backend, with no compiled runs yet and three kept at most."""
    monkeypatch.setattr(_backend._COMPILER, "_maxsize", 3)
    out = TorchBackend()
    out.cache_clear()
    return out


class TestFromArray:
    """The backend holds data as tensors of their own dtype."""

    @pytest.mark.parametrize("dtype", ["float64", "float16", "uint8", "complex128"])
    def test_keeps_dtype(self, dtype):
        """Data keep their dtype, though torch's default is float32."""
        out = TorchBackend().from_array(np.ones(3, dtype))
        assert isinstance(out, torch.Tensor)
        assert out.dtype == getattr(torch, dtype)

    def test_read_only_copied(self, patch):
        """Read-only data, as a patch's, are copied, with no warning."""
        assert not patch.data.flags.writeable
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = TorchBackend().from_array(patch.data)
        np.testing.assert_array_equal(out.numpy(), patch.data)

    def test_reversed_copied(self):
        """Reversed data, which torch takes no negative strides of, are copied."""
        data = np.arange(4.0)[::-1]
        np.testing.assert_array_equal(TorchBackend().from_array(data).numpy(), data)

    def test_big_endian_held_native(self):
        """Big-endian data are held in native order, with the same values."""
        data = np.arange(4, dtype=">f4")
        out = TorchBackend().from_array(data)
        assert out.dtype == torch.float32
        np.testing.assert_array_equal(out.numpy(), data)

    @pytest.mark.parametrize(
        "dtype, match",
        [(np.longdouble, "no tensors of dtype"), (np.uint32, "few operations")],
    )
    def test_refused(self, dtype, match):
        """A dtype torch has no tensors of, or few operations for, is refused."""
        with pytest.raises(ParameterError, match=match):
            TorchBackend().from_array(np.ones(3, dtype))

    def test_own_tensor_as_is(self):
        """A tensor is handed back as it is."""
        data = torch.ones(3)
        assert TorchBackend().from_array(data) is data


class TestPrecision:
    """Precision follows the data's dtype, as on NumPy."""

    pipe = dc.Pipeline().detrend("time").taper(time=0.1).dft("time").abs()

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_kept(self, patch, dtype):
        """Single stays single and double stays double, piped and eagerly."""
        on_torch = patch.new(data=np.asarray(patch.data, dtype)).set_backend("pytorch")
        for out in (self.pipe(on_torch), one_at_a_time(self.pipe, on_torch)):
            assert out.data.dtype == getattr(torch, np.dtype(dtype).name)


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
        assert_close(out, one_at_a_time(self.pipe, second))

    def test_conjugate_view_own_run(self, patch, backend):
        """A conjugate view, which torch holds unresolved, compiles its own run."""
        data = patch.set_backend(backend).data.to(torch.complex128) * (1 + 2j)
        pipe = dc.Pipeline().real()
        pipe(patch.set_backend(backend).new(data=data))
        out = pipe(patch.set_backend(backend).new(data=data.conj()))
        np.testing.assert_array_equal(out.data.numpy(), data.real.numpy())

    def test_no_reuse_other_shape(self, patch, backend):
        """A patch of another shape compiles its own."""
        self.pipe(patch.set_backend(backend))
        self.pipe(patch.select(time=(0, 100), samples=True).set_backend(backend))
        assert backend.cache_info()[:2] == (0, 2)

    def test_dascore_kernels_run_as_they_are(self, patch, backend):
        """DASCore's own kernels, as demean's, run between compiled runs."""
        pipe = dc.Pipeline().detrend("time").demean("time").abs()
        assert_close(pipe(patch.set_backend(backend)), pipe(patch))
        assert backend.cache_info()[1:] == (2, 3, 2)

    def test_untraceable_run_step_by_step(self, patch, backend):
        """A run which fails to trace, branching on the data, goes step by step."""
        pipe = dc.Pipeline().abs().pipe(_Branching())
        out = pipe(patch.set_backend(backend))
        assert_close(out, patch.new(data=np.abs(patch.data) + 1))
        assert backend.cache_info()[1:] == (1, 3, 0)

    def test_other_dtype_refused(self, patch, backend):
        """A kernel making another dtype than the metadata state is refused."""
        pipe = dc.Pipeline().abs().pipe(Narrowing())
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
        assert isinstance(out.data, torch.Tensor)
        assert_close(out, expected)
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
        assert_close(pipe(short.set_backend(backend)), pipe(short))
        assert backend.cache_info().currsize == 0

    def test_too_short_raises(self, short):
        """Shorter than scipy's padding, it raises as scipy does."""
        with pytest.raises(ValueError, match="padlen"):
            short.set_backend("pytorch").pass_filter(time=(None, 10))


class TestEntryPoint:
    """DASCore finds the backend by name, with no import of daskernel."""

    script = textwrap.dedent(
        """
        import sys
        import numpy as np
        import dascore as dc

        assert "daskernel" not in sys.modules
        patch = dc.get_example_patch().set_backend("pytorch")
        assert type(patch.backend).__module__ == "daskernel.pytorch._backend"
        processor = type(patch).detrend.__processor__
        kernel = processor.kernel_for("torch", "pytorch")
        assert kernel.__module__ == "daskernel.pytorch._kernels"
        out = patch.detrend("time")
        assert type(out.data).__module__.startswith("torch")
        assert str(out.data.dtype) == "torch.float64"

        path = sys.argv[1]
        dc.get_example_patch().io.write(path, "dasdae")
        lazy = dc.spool(path).set_backend("lazy[pytorch]")[0]
        loaded = lazy.angle().abs().load()
        assert loaded.backend.name == "pytorch"
        expected = dc.spool(path)[0].angle().abs()
        assert np.allclose(loaded.data.numpy(), expected.data)
        """
    )

    def test_set_backend_by_name(self, tmp_path):
        """A fresh process gets daskernel's backend and kernels by name alone."""
        path = tmp_path / "patch.h5"
        cmd = [sys.executable, "-c", self.script, str(path)]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr
