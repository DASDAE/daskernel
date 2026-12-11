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
