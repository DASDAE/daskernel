"""The JAX backend: JAX arrays, with runs of daskernel's kernels compiled."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any

import jax
import numpy as np
from dascore.backends import ArrayAPIBackend
from dascore.exceptions import ParameterError

from daskernel._compile import CacheInfo, ChainCompiler
from daskernel.jax import _filters, _kernels, _signal, _spectral


def _compile(chain, data, arrays):
    """Return a chain traced and compiled now, for arguments like these."""
    return jax.jit(chain).trace(data, arrays).lower().compile()


def _signature(data) -> Hashable:
    """Return what a compiled run is specialized to: shape, dtype, placement."""
    return tuple(data.shape), np.dtype(data.dtype), data.sharding


# The modules of daskernel's kernels.
_MODULES = {x.__name__ for x in (_filters, _kernels, _signal, _spectral)}


def _compiles(step) -> bool:
    """Whether a step's kernel is daskernel's and traces: findiff's orders don't."""
    if step.kernel is _signal._differentiate:
        return step.processor.order == 2
    return getattr(step.kernel, "__module__", None) in _MODULES


# The compiled runs of every jax backend; a run's key holds the device.
_COMPILER = ChainCompiler(_compile, _signature, _compiles, maxsize=64)


class JaxBackend(ArrayAPIBackend):
    """
    JAX arrays, on which runs of daskernel's kernels are compiled with `jax.jit`.

    Each run of consecutive steps with daskernel's kernels, of those a
    [`Pipeline`](`dascore.Pipeline`) or a lazy array hands `run_chain`, is
    compiled as one function of the data and of the arrays in the steps'
    plans, and kept for data of the same shape, dtype and device. Steps
    with DASCore's own kernels run as they are between them.

    Parameters
    ----------
    device
        The JAX device arrays are put on; None leaves them on JAX's default.

    Examples
    --------
    >>> import dascore as dc
    >>> patch = dc.get_example_patch().set_backend("jax")
    >>> pipe = dc.Pipeline().detrend("time").pass_filter(time=(None, 10)).abs()
    >>> out = pipe(patch)
    """

    name = "jax"
    array_type = "jax.Array"
    module = "jax.numpy"

    def from_array(self, array: Any) -> Any:
        """
        Return an array as a JAX array, keeping its dtype.

        Big-endian data are put in native byte order, which keeps their
        values; data of a dtype JAX has no arrays of, as long double, are
        refused rather than narrowed.

        Raises
        ------
        ParameterError
            If JAX cannot hold the data's dtype.
        """
        if isinstance(array, np.ndarray) and not array.dtype.isnative:
            array = array.astype(array.dtype.newbyteorder("="))
        try:
            return super().from_array(array)
        except TypeError as error:
            msg = f"JAX has no arrays of dtype {array.dtype}: {error}"
            raise ParameterError(msg) from error

    def run_chain(self, steps: Sequence[Any], data: Any) -> Any:
        """Return the steps run on the data, daskernel's kernels compiled."""
        return _COMPILER.run(steps, data, self.from_array)

    def cache_info(self) -> CacheInfo:
        """
        Return how the compiled runs, which every jax backend shares, are used.

        Examples
        --------
        >>> from daskernel.jax import JaxBackend
        >>> info = JaxBackend().cache_info()
        >>> assert info.currsize <= info.maxsize
        """
        return _COMPILER.cache_info()

    def cache_clear(self) -> None:
        """Forget the compiled runs, which every jax backend shares."""
        _COMPILER.cache_clear()
