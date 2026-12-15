"""
JAX kernels for DASCore's operations, and the ``jax`` backend which runs them.

DASCore imports this module through the ``jax`` entry point of
``dascore.kernels`` the first time the backend is named, so
``patch.set_backend("jax")`` needs no import of it. A pipeline or lazy array
on the backend hands its runs of operations to `JaxBackend.run_chain`, which
compiles those with daskernel's kernels.

Importing it turns on JAX's 64-bit mode for the process, so precision
follows the data: float64 stays float64 and float32 stays float32, as on
NumPy, whose dtypes DASCore's metadata state.

Examples
--------
>>> import dascore as dc
>>> patch = dc.get_example_patch().set_backend("jax")
>>> assert patch.backend.name == "jax"
>>> out = patch.taper(time=0.05).pass_filter(time=(None, 10))
"""

import jax

jax.config.update("jax_enable_x64", True)

from daskernel.jax._backend import JaxBackend

# Registers the kernels with DASCore.
from daskernel.jax import _coherence, _filters, _kernels, _signal, _spectral, _template

__all__ = ["JaxBackend"]
