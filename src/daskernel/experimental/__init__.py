"""
New, experimental patch operations, as ``patch.experimental.<op>``.

No stability promise: any may change or go in any release. Each has a NumPy
kernel. DASCore finds the namespace through its ``dascore.patch_namespace``
entry point, so nothing needs to import it.

Examples
--------
>>> import dascore as dc
>>> patch = dc.get_example_patch().update_attrs(data_type="strain")
>>> velocity = patch.experimental.fk_rescale()
"""

from dascore.utils.namespace import PatchNameSpace

from daskernel.experimental._coherence import LocalSimilarity, Semblance
from daskernel.experimental._spectral import FkRescale, GaugeResponse


class ExperimentalNameSpace(PatchNameSpace):
    """New, experimental patch operations, with no stability promise."""

    name = "experimental"

    fk_rescale = FkRescale.fk_rescale
    gauge_response = GaugeResponse.gauge_response
    local_similarity = LocalSimilarity.local_similarity
    semblance = Semblance.semblance


__all__ = [
    "ExperimentalNameSpace",
    "FkRescale",
    "GaugeResponse",
    "LocalSimilarity",
    "Semblance",
]
