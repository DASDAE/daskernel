"""The PyTorch backend: tensors, with runs of daskernel's kernels compiled."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any

import numpy as np
import torch
from dascore.backends import ArrayAPIBackend
from dascore.exceptions import ParameterError
from torch.fx.experimental.proxy_tensor import make_fx

from daskernel._compile import CacheInfo, ChainCompiler
from daskernel.pytorch import _filters, _kernels, _signal, _spectral

# Dtypes torch holds but has few operations for.
_REFUSED = {torch.uint16, torch.uint32, torch.uint64}


def _held(arrays, device) -> tuple:
    """Return each step's arrays as tensors, so a compiled run takes them."""
    return tuple(tuple(_kernels._tensor(x, device) for x in y) for y in arrays)


def _compile(chain, data, arrays):
    """
    Return a chain traced on fake tensors, its Python run once as JAX traces
    it, since Dynamo cannot follow DASCore's NumPy dtype checks, then
    compiled by `torch.compile` at its first call.
    """
    graph = make_fx(chain, tracing_mode="fake")(data, _held(arrays, data.device))
    # The graph's own forward, so Dynamo's cache of it goes with the graph;
    # half precision rounded at each cast, as eagerly.
    options = {"emulate_precision_casts": True}
    compiled = torch.compile(
        graph.forward, fullgraph=True, dynamic=False, options=options
    )
    return lambda data, arrays: compiled(data, _held(arrays, data.device))


def _signature(data) -> Hashable:
    """Return what a compiled run is specialized to: shape, dtype, device, views."""
    return tuple(data.shape), data.dtype, data.device, data.is_conj(), data.is_neg()


# The modules of daskernel's kernels.
_MODULES = {x.__name__ for x in (_filters, _kernels, _signal, _spectral)}


def _compiles(step) -> bool:
    """Whether a step's kernel is daskernel's, and raises alike traced."""
    if getattr(step.kernel, "__module__", None) not in _MODULES:
        return False
    # A pole at one is refused eagerly; traced, the sections are unknown.
    sos = step.plan.get("sos")
    return sos is None or not np.any(1 + sos[:, 4] + sos[:, 5] == 0)


# The compiled runs of every pytorch backend; a run's key holds the device.
_COMPILER = ChainCompiler(_compile, _signature, _compiles, maxsize=64)


class TorchBackend(ArrayAPIBackend):
    """
    PyTorch tensors, on which runs of daskernel's kernels are compiled.

    Each run of consecutive steps with daskernel's kernels, of those a
    [`Pipeline`](`dascore.Pipeline`) or a lazy array hands `run_chain`, is
    traced with `make_fx` and compiled with `torch.compile` as one function
    of the data and of the arrays in the steps' plans, and kept for data of
    the same shape, dtype and device. Steps with DASCore's own kernels run as
    they are between them.

    Parameters
    ----------
    device
        The torch device tensors are put on; None leaves them on torch's default.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch().set_backend("pytorch")
    >>> pipe = dc.Pipeline().detrend("time").taper(time=0.05).abs()
    >>> out = pipe(patch)
    """

    name = "pytorch"
    array_type = "torch.Tensor"

    def from_array(self, array: Any) -> Any:
        """
        Return an array as a tensor, keeping its dtype.

        NumPy data which are big-endian, not writable or reversed, which torch
        takes none of, are copied. Data of a dtype torch, or the device, has no
        tensors of, as long double, or few operations for, as uint32, are
        refused rather than narrowed.

        Raises
        ------
        ParameterError
            If torch cannot hold the data's dtype.
        """
        if isinstance(array, np.ndarray) and not (
            array.dtype.isnative
            and array.flags.writeable
            and min(array.strides, default=0) >= 0
        ):
            array = array.astype(array.dtype.newbyteorder("="))
        try:
            out = super().from_array(array)
        except TypeError as error:
            msg = f"PyTorch has no tensors of dtype {array.dtype}: {error}"
            raise ParameterError(msg) from error
        if out.dtype in _REFUSED:
            msg = f"PyTorch has few operations on {out.dtype}; convert the data first."
            raise ParameterError(msg)
        return out

    def run_chain(self, steps: Sequence[Any], data: Any) -> Any:
        """Return the steps run on the data, daskernel's kernels compiled."""
        return _COMPILER.run(steps, data, self.from_array)

    def cache_info(self) -> CacheInfo:
        """
        Return how the compiled runs, which every pytorch backend shares, are used.

        Examples
        --------
        >>> from daskernel.pytorch import TorchBackend
        >>> info = TorchBackend().cache_info()
        >>> assert info.currsize <= info.maxsize
        """
        return _COMPILER.cache_info()

    def cache_clear(self) -> None:
        """Forget the compiled runs, which every pytorch backend shares."""
        _COMPILER.cache_clear()
