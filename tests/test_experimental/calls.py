"""Calls of each experimental operation and option, patch to patch, and their patch."""

from __future__ import annotations

import dascore as dc
import numpy as np

# The example patch, as strain.
PATCH = dc.get_example_patch().update_attrs(data_type="strain")
# Slownesses in s/m, either way along the fibre.
SLOWNESS = np.linspace(-0.002, 0.002, 9)
# Fewer, for the costlier local slant stacks.
FEW = SLOWNESS[::2]

CALLS = {
    "fk_rescale": lambda x: x.experimental.fk_rescale(),
    "fk_rescale/max_velocity": lambda x: x.experimental.fk_rescale(max_velocity=3000),
    "fk_rescale/quantity": lambda x: x.experimental.fk_rescale(
        max_velocity=dc.get_quantity("3 km/s")
    ),
    "fk_rescale/time_first": lambda x: x.transpose().experimental.fk_rescale(),
    "gauge_response": lambda x: x.experimental.gauge_response(10),
    "gauge_response/quantity": lambda x: x.experimental.gauge_response(
        dc.get_quantity("0.01 km")
    ),
    "gauge_response/invert": lambda x: x.experimental.gauge_response(10, invert=True),
    "gauge_response/water_level": lambda x: x.experimental.gauge_response(
        10, invert=True, water_level=0.3
    ),
    "gauge_response/time_first": lambda x: x.transpose().experimental.gauge_response(
        10
    ),
    "local_similarity": lambda x: x.experimental.local_similarity(0.05),
    "local_similarity/samples": lambda x: x.experimental.local_similarity(
        11, samples=True
    ),
    "local_similarity/neighbors": lambda x: x.experimental.local_similarity(
        0.05, neighbors=2
    ),
    "local_similarity/max_lag": lambda x: x.experimental.local_similarity(
        0.05, max_lag=0.02
    ),
    "local_similarity/quantity": lambda x: x.experimental.local_similarity(
        dc.get_quantity("50 ms"), max_lag=dc.get_quantity("20 ms")
    ),
    "local_similarity/time_first": lambda x: (
        x.transpose().experimental.local_similarity(0.05)
    ),
    "local_slowness": lambda x: x.experimental.local_slowness(FEW, 0.05, 2),
    "local_slowness/samples": lambda x: x.experimental.local_slowness(
        FEW, 11, 2, samples=True
    ),
    "local_slowness/semblance": lambda x: x.experimental.local_slowness(
        FEW, 0.05, 2, semblance=True
    ),
    "local_slowness/quantity": lambda x: x.experimental.local_slowness(
        FEW * 1000 * dc.get_quantity("s/km"), dc.get_quantity("50 ms"), 2
    ),
    "local_slowness/time_first": lambda x: x.transpose().experimental.local_slowness(
        FEW, 0.05, 2
    ),
    "semblance": lambda x: x.experimental.semblance(SLOWNESS, 0.05),
    "semblance/samples": lambda x: x.experimental.semblance(SLOWNESS, 11, samples=True),
    "semblance/quantity": lambda x: x.experimental.semblance(
        SLOWNESS * 1000 * dc.get_quantity("s/km"), dc.get_quantity("50 ms")
    ),
    "semblance/time_first": lambda x: x.transpose().experimental.semblance(
        SLOWNESS, 0.05
    ),
    "template_match": lambda x: x.experimental.template_match(
        x.select(time=(100, 150), samples=True)
    ),
    "template_match/unstacked": lambda x: x.experimental.template_match(
        x.select(time=(100, 150), samples=True), stack=False
    ),
    "template_match/channels": lambda x: x.experimental.template_match(
        x.select(time=(100, 150), distance=(50, 99), samples=True)
    ),
    "template_match/time_first": lambda x: x.transpose().experimental.template_match(
        x.select(time=(100, 150), samples=True)
    ),
}
