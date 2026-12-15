"""
PyTorch kernels for DASCore's operations, and the ``pytorch`` backend which runs them.

DASCore imports this module through the ``pytorch`` entry point of
``dascore.kernels`` the first time the backend is named, so
``patch.set_backend("pytorch")`` needs no import of it. A pipeline or lazy
array on the backend hands its runs of operations to `TorchBackend.run_chain`,
which compiles those with daskernel's kernels.

Precision follows the data: float64 stays float64 and float32 stays float32,
as on NumPy, whose dtypes DASCore's metadata state.

Examples
--------
>>> import dascore as dc
>>> patch = dc.get_example_patch().set_backend("pytorch")
>>> assert patch.backend.name == "pytorch"
>>> out = patch.taper(time=0.05).dft("time")
"""

from daskernel.pytorch._backend import TorchBackend

# Registers the kernels with DASCore.
from daskernel.pytorch import (
    _coherence,
    _filters,
    _kernels,
    _signal,
    _spectral,
    _template,
)

__all__ = ["TorchBackend"]
