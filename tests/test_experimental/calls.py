"""Calls of each experimental operation and option, patch to patch, and their patch."""

from __future__ import annotations

import dascore as dc

# The example patch, as strain.
PATCH = dc.get_example_patch().update_attrs(data_type="strain")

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
}
