"""The experimental namespace, found through its entry point."""

from __future__ import annotations

import subprocess
import sys
from importlib.metadata import entry_points

import dascore as dc

from daskernel.experimental import ExperimentalNameSpace


class TestNamespace:
    """`patch.experimental` is daskernel's, from an installed entry point."""

    def test_entry_point(self):
        """The installed entry point names the namespace a patch hands out."""
        (point,) = entry_points(group="dascore.patch_namespace", name="experimental")
        assert point.load() is ExperimentalNameSpace
        assert isinstance(dc.get_example_patch().experimental, ExperimentalNameSpace)

    def test_base_install(self):
        """A fresh process finds and runs it unimported, importing no JAX or torch."""
        code = (
            "import sys, dascore as dc; "
            "patch = dc.get_example_patch().update_attrs(data_type='strain'); "
            "patch.experimental.fk_rescale(); patch.experimental.gauge_response(10); "
            "assert not {'jax', 'torch'} & set(sys.modules), sys.modules.keys()"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True)
        assert result.returncode == 0, result.stderr
