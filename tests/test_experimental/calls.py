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
# Eight channels of it with a NaN, an infinity, a dead channel and silence.
_DATA = np.array(PATCH.data[:8, :300])
_DATA[2] = _DATA[:, 100:150] = 0
_DATA[5, 200], _DATA[6, 250] = np.nan, np.inf
EDGES = PATCH.isel(distance=slice(0, 8), time=slice(0, 300)).new(data=_DATA)
# Noise then a step: NumPy's median, between them, sinks the noise below the
# rounding floor, where a lower median would not.
_STEP = np.random.default_rng(0).standard_normal((2, 200)) * 1e-4
_STEP[:, 100:] += 1e6
STEP = EDGES.isel(distance=slice(0, 2), time=slice(0, 200)).new(data=_STEP)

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

# Calls of the coherence operations on `EDGES`, past its end channels, and
# of template matching.
EDGE_CALLS = {
    "local_similarity": lambda x: x.experimental.local_similarity(
        5, neighbors=9, max_lag=2, samples=True
    ),
    # Whole and fractional shifts, some past the data.
    "semblance": lambda x: x.experimental.semblance(
        [-0.02, -0.008, 0, 0.005, 0.02], 5, samples=True
    ),
    "local_slowness": lambda x: x.experimental.local_slowness(
        [-0.02, -0.008, 0, 0.005, 0.02], 5, neighbors=9, samples=True
    ),
    # Another dimension, and time first.
    "local_similarity/extra_dim": lambda x: (
        x.append_dims(shot=2)
        .transpose("time", "shot", "distance")
        .experimental.local_similarity(3, max_lag=1, samples=True)
    ),
    "semblance/extra_dim": lambda x: (
        x.append_dims(shot=2)
        .transpose("time", "shot", "distance")
        .experimental.semblance([0.005], 3, samples=True)
    ),
    "local_slowness/extra_dim": lambda x: (
        x.append_dims(shot=2)
        .transpose("time", "shot", "distance")
        .experimental.local_slowness([-0.008, 0.005], 3, 2, True, samples=True)
    ),
    # An empty one.
    "semblance/empty_dim": lambda x: x.append_dims(shot=0).experimental.semblance(
        [0.005], 3, samples=True
    ),
    "local_slowness/empty_dim": lambda x: x.append_dims(
        shot=0
    ).experimental.local_slowness([0.005], 3, samples=True),
    "template_match": lambda x: x.experimental.template_match(
        x.select(time=(0, 50), samples=True)
    ),
    # Each channel, in another order than the data's.
    "template_match/unstacked": lambda x: x.experimental.template_match(
        x.select(time=(0, 50), samples=True).flip("distance"), stack=False
    ),
    "template_match/no_channels": lambda x: x.experimental.template_match(
        x.isel(distance=slice(0, 0), time=slice(0, 50))
    ),
}
