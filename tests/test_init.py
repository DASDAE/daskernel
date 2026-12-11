"""Tests for the daskernel package itself."""

from __future__ import annotations

import subprocess
import sys

import daskernel


class TestImport:
    """Importing daskernel costs no array library."""

    def test_no_array_library(self):
        """Importing daskernel, or its compiling helper, imports no JAX or torch."""
        code = (
            "import sys, daskernel, daskernel._compile; "
            "assert not {'jax', 'torch'} & set(sys.modules), sys.modules.keys()"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True)
        assert result.returncode == 0, result.stderr

    def test_version(self):
        """The package states its version."""
        assert isinstance(daskernel.__version__, str)
