"""Conformance of the PyTorch kernels with DASCore's NumPy kernels; see `harness`."""

from __future__ import annotations

import functools

import dascore as dc
import numpy as np
import pytest

from tests.harness import (
    NEEDS_SOURCE,
    assert_pipeline,
    check_plan_keys,
    check_run,
    harvest,
    runs,
)

# The operations daskernel.pytorch has kernels for.
_TAGS = {"abs", "real", "imag", "angle", "conj", "detrend", "taper", "dft", "idft"}
_TAGS |= {"flip", "roll", "normalize", "standardize", "radians_to_strain"}
_TAGS |= {"integrate", "hilbert", "envelope", "velocity_to_strain_rate_edgeless"}
_assert_pipeline = functools.partial(assert_pipeline, backend="pytorch")


def _holds(dtype) -> bool:
    """Whether torch holds a dtype: numbers, but not long double or wide unsigned."""
    dtype = np.dtype(dtype)
    if dtype.kind == "u":
        return dtype.itemsize == 1
    return dtype.kind in "bi" or (dtype.kind in "fc" and np.finfo(dtype).bits <= 64)


@NEEDS_SOURCE
class TestDascoreCalls:
    """Each run in DASCore's calls of an operation with a PyTorch kernel agrees."""

    @pytest.mark.parametrize("name", list(harvest("pytorch")))
    def test_call(self, name):
        """On pytorch, eager and piped, as on NumPy: values, dtype and errors."""
        found = runs(name, "pytorch")
        assert found
        for processor, patch, expected in found:
            check_run(processor, patch, expected, "pytorch", _holds)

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
    "filtered": dc.Pipeline().detrend("time").taper(time=0.1).abs(),
    "envelope": dc.Pipeline().dft("time").conj().idft().real().abs(),
    "spectrum": dc.Pipeline().taper(time=0.05).dft("time", real=True, output="PSD"),
    "phase": dc.Pipeline().dft("time", real=True).angle(),
    # No radians in the example's units: strain is skipped.
    "signal": dc.Pipeline()
    .radians_to_strain()
    .integrate("distance")
    .envelope("time")
    .roll(time=3, samples=True)
    .standardize("distance"),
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


class TestNormalizeEmpty:
    """A window over no samples gives no samples, as NumPy's."""

    def test_empty(self):
        """An empty selection."""
        patch = dc.get_example_patch(shape=(7, 33)).select(time=(1, 2), relative=True)
        pipe = dc.Pipeline().normalize("time", norm="l2", window=3, samples=True)
        _assert_pipeline(pipe, patch)
