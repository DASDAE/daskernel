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

from daskernel.experimental._coherence import (
    LocalSimilarity,
    LocalSlowness,
    Semblance,
)
from daskernel.experimental._spectral import FkRescale, GaugeResponse
from daskernel.experimental._template import TemplateMatch


class ExperimentalNameSpace(PatchNameSpace):
    """New, experimental patch operations, with no stability promise."""

    name = "experimental"

    fk_rescale = FkRescale.fk_rescale
    gauge_response = GaugeResponse.gauge_response
    local_similarity = LocalSimilarity.local_similarity
    local_slowness = LocalSlowness.local_slowness
    semblance = Semblance.semblance
    template_match = TemplateMatch.template_match


__all__ = [
    "ExperimentalNameSpace",
    "FkRescale",
    "GaugeResponse",
    "LocalSimilarity",
    "LocalSlowness",
    "Semblance",
    "TemplateMatch",
]
