"""
Kernels for DASCore's patch operations on array libraries other than NumPy.

Each library has a namespace, `daskernel.jax` or `daskernel.pytorch`, which
registers a backend under its own name and the kernels that backend runs.
DASCore imports a namespace through its `dascore.kernels` entry point the
first time the backend is named, as in ``patch.set_backend("jax")``, so
nothing needs to import it. Importing `daskernel` imports no array library.
"""

from importlib.metadata import version

__version__ = version("daskernel")
