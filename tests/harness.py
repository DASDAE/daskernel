"""
Conformance of a namespace's kernels with DASCore's NumPy kernels.

DASCore's own calls are run: those `scripts/differential_check.py` compares
across versions, and the dtype sweep of `tests/test_core/test_processor.py`,
which takes the experimental calls too. Each run of an operation a namespace
has a kernel for is run again on its backend, eagerly and as a pipeline, and
compared with NumPy's. The calls are read from the checkout DASCore is
installed from, editable.
"""

from __future__ import annotations

import ast
import functools
import inspect
import runpy
import warnings
from contextlib import contextmanager, suppress
from pathlib import Path

import dascore as dc
import numpy as np
import pytest
from dascore.exceptions import ParameterError

from daskernel.experimental import TemplateMatch
from tests.test_experimental.calls import CALLS, EDGE_CALLS, EDGES, PATCH

# The backends of daskernel's namespaces.
BACKENDS = ("jax", "pytorch")
# The checkout DASCore is installed from, editable, whose calls are run.
_SOURCE = Path(dc.__file__).parents[1]
_HAS_SOURCE = (_SOURCE / "scripts").is_dir()
NEEDS_SOURCE = pytest.mark.skipif(
    not _HAS_SOURCE,
    reason="DASCore is not installed from a checkout, whose calls are run.",
)
# What the sweep's tables are read from, without running the rest of it.
_SWEEP_NAMES = {"_DTYPES", "_MORE_CALLS", "_as_dtype"}
# By the precision of the result, relative to the largest value; dB
# spectra of single precision data lose most, far below their peak.
_TOLERANCE = {16: 4e-3, 32: 1e-4, 64: 1e-10}


class Narrowing(dc.PatchProcessor):
    """State the data's dtype, while the kernel makes float32."""

    name = None

    def get_dtype(self, dtype):
        """Keep the dtype, which the kernel does not."""
        return dtype


def one_at_a_time(pipe: dc.Pipeline, patch: dc.Patch) -> dc.Patch:
    """Return a patch run through a pipeline's steps, chained eagerly."""
    return functools.reduce(lambda out, step: step(out), pipe.steps, patch)


def assert_close(actual: dc.Patch, expected: dc.Patch):
    """Assert two patches hold the same dtype and nearly the same values."""
    got, want = np.asarray(actual.data), np.asarray(expected.data)
    assert got.dtype == want.dtype
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-10 * np.abs(want).max())


def _processor(tag: str):
    """Return the class of a patch method's operation."""
    return getattr(dc.Patch, tag).__processor__


def ours(kind, backend: str, processor=None) -> bool:
    """Whether a namespace has the kernel of a class of operation, or of a processor."""
    kernel = kind.kernel_for(backend, backend, processor=processor)
    return getattr(kernel, "__module__", "").startswith(f"daskernel.{backend}")


def _definitions(path: Path, names: set[str]) -> dict:
    """Return the module-level names of a file, run without the rest of it."""
    tree = ast.parse(path.read_text("utf-8"))
    nodes = []
    for node in tree.body:
        named = getattr(node, "name", None) or getattr(node, "targets", [None])[0]
        if getattr(named, "id", named) in names:
            nodes.append(node)
    namespace = {"np": np, "dc": dc}
    exec(compile(ast.Module(nodes, []), str(path), "exec"), namespace)
    return namespace


@functools.cache
def _tables() -> tuple[dict, dict]:
    """Return DASCore's differential check script, and the sweep's tables."""
    check = runpy.run_path(str(_SOURCE / "scripts" / "differential_check.py"))
    path = _SOURCE / "tests" / "test_core" / "test_processor.py"
    return check, _definitions(path, _SWEEP_NAMES)


@functools.cache
def _calls() -> dict:
    """Return DASCore's calls, by name, as functions of nothing."""
    check, sweep = _tables()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        calls = {f"calls/{k}": v for k, v in check["get_calls"]().items()}
    calls |= check["get_matrix_calls"]()
    # The dtype sweep: every call on every dtype, as DASCore's test runs it.
    square = check["make_arrays"]()["float64"]
    longer = dc.get_example_patch(shape=(10, 200))
    for dtype in sweep["_DTYPES"]:
        matrix = check["_matrix_patch"](sweep["_as_dtype"](square, dtype))
        data = sweep["_as_dtype"](np.asarray(longer.data), dtype)
        other = longer.new(data=data)
        for name, call in check["MATRIX_CALLS"].items():
            calls[f"sweep/{dtype}/{name}"] = functools.partial(call, matrix)
        for number, call in enumerate(sweep["_MORE_CALLS"]):
            calls[f"sweep/{dtype}/more_{number}"] = functools.partial(call, other)
        strain = PATCH.new(data=sweep["_as_dtype"](np.asarray(PATCH.data), dtype))
        for name, call in CALLS.items():
            calls[f"experimental/{dtype}/{name}"] = functools.partial(call, strain)
    for dtype in ("float32", "float64", "complex128"):
        data = np.asarray(EDGES.data)
        data = data + 1j * data[::-1] if dtype.startswith("c") else data
        edges = EDGES.new(data=data.astype(dtype))
        for name, call in EDGE_CALLS.items():
            calls[f"edges/{dtype}/{name}"] = functools.partial(call, edges)
    return calls


@contextmanager
def _recording():
    """
    Note each run, on NumPy data, of an operation daskernel has a kernel for:
    the operation, its patch, and what it gave or raised.

    Observed, not steered, as DASCore's dtype sweep observes its runs.
    """
    found = []
    run = dc.PatchProcessor.run

    def noted(processor, patch) -> bool:
        numpy = isinstance(patch, dc.Patch) and isinstance(patch.data, np.ndarray)
        return numpy and any(ours(type(processor), x) for x in BACKENDS)

    def recorded(self, patch):
        try:
            out = run(self, patch)
        except Exception as error:
            if noted(self, patch):
                found.append((self, patch, error))
            raise
        if noted(self, patch) and isinstance(out, dc.Patch):
            found.append((self, patch, out))
        return out

    with pytest.MonkeyPatch.context() as context, warnings.catch_warnings():
        context.setattr(dc.PatchProcessor, "run", recorded)
        warnings.simplefilter("ignore")
        yield found


def _noted(name: str) -> list:
    """Return the noted runs of one of DASCore's calls."""
    with _recording() as found, suppress(Exception):
        _calls()[name]()
    # A window takes its operation by capturing it, which runs nothing and
    # hands the patch back, as an operation which changes nothing does too.
    return [x for x in found if x[2] is not x[1] or x[0](x[1]) is x[1]]


def runs(name: str, backend: str) -> list:
    """Return the noted runs of one of DASCore's calls, of a backend's kernels."""
    return [x for x in _noted(name) if ours(type(x[0]), backend, x[0])]


@functools.cache
def _harvest() -> dict[str, list]:
    """Return the processors with daskernel's kernels each of DASCore's calls runs."""
    if not _HAS_SOURCE:
        return {}
    return {name: [x for x, *_ in _noted(name)] for name in _calls()}


def harvest(backend: str) -> dict[str, set[str]]:
    """Return the calls which run a backend's kernels, and of which operations."""
    found = {
        k: {x.name for x in v if ours(type(x), backend, x)}
        for k, v in _harvest().items()
    }
    return {name: tags for name, tags in found.items() if tags}


def _largest(*patches) -> float:
    """Return the largest finite magnitude the patches hold, or one if none."""
    values = [np.abs(np.asarray(x.data, np.complex128)).ravel() for x in patches]
    values = np.concatenate(values)
    return float(values[np.isfinite(values)].max(initial=0)) or 1.0


def assert_same(actual, expected, given, atol=None):
    """
    Assert two patches hold the same dims, dtype, and values to precision.

    The precision is relative to the largest value of the result or of the
    patch it was computed from, since one is near zero where the other is
    not, as after a detrend, unless `atol` is given. Where NumPy's values are
    infinite or NaN, so must the others be, though not alike: which an FFT
    makes of an infinity depends on its algorithm.
    """
    assert actual.dims == expected.dims
    got, want = np.asarray(actual.data), np.asarray(expected.data)
    assert got.shape == want.shape
    assert got.dtype.newbyteorder("=") == want.dtype.newbyteorder("=")
    if want.dtype.kind not in "fc":
        np.testing.assert_array_equal(got, want)
        return
    finite = np.isfinite(want)
    np.testing.assert_array_equal(np.isfinite(got), finite)
    got, want = got[finite], want[finite]
    bits = np.finfo(want.dtype).bits
    # NumPy's FFTs take half precision data in single, whatever the result.
    if given.dtype.char == "e":
        bits = min(bits, 32)
    tolerance = _TOLERANCE[bits]
    scale = _largest(expected, given)
    atol = tolerance * scale if atol is None else atol
    np.testing.assert_allclose(got, want, rtol=tolerance, atol=atol)


def assert_picks(actual, expected, given, processor):
    """
    Assert two runs of `local_slowness` agree but at near-ties: picks may
    differ where NumPy's semblances of both are within the tie tolerance and
    twice the harness's, as semblances within the harness's of NumPy's pick.
    """
    real = np.finfo(np.asarray(expected.data).dtype)
    if processor.semblance:
        # Semblance is at most one: precise relative to that, not the data.
        assert_same(actual, expected, given, _TOLERANCE[real.bits])
        return
    plan = processor.get_metadata(given.drop_data())[1]
    grid, data = plan["slowness"], np.asarray(given.data)
    # Each pick names one slowness, and is NaN where NumPy's is.
    assert len(np.unique(grid.astype(real.dtype))) == len(grid)
    nan = [np.isnan(np.asarray(x.data)) for x in (actual, expected)]
    np.testing.assert_array_equal(*nan)
    # NumPy's semblance of each slowness alone.
    rows = [
        plan | {"shifts": plan["shifts"][[x]], "slowness": grid[[x]], "semblance": True}
        for x in range(len(grid))
    ]
    with np.errstate(invalid="ignore"):
        semblance = np.stack([processor.numpy_kernel(data, **x) for x in rows])

    def at(patch):
        """Return a run's picks as NumPy's semblance of each."""
        picks = np.asarray(patch.data)
        which = picks == grid.astype(picks.dtype).reshape(-1, *[1] * picks.ndim)
        assert (which.any(0) | np.isnan(picks)).all()
        found = np.take_along_axis(semblance, which.argmax(0)[None], 0)[0]
        return patch.new(
            data=np.where(np.isnan(picks), np.nan, found).astype(picks.dtype)
        )

    tie = 8 * (plan["shifts"].shape[1] + plan["window"]) * real.eps
    assert_same(at(actual), at(expected), given, tie + 2 * _TOLERANCE[real.bits])


# How runs of an operation are compared, if not by `assert_same`.
_COMPARE = {"local_slowness": assert_picks}


def _numpy_run(processor, patch):
    """Return what an operation gives, or raises, on NumPy data."""
    try:
        return processor(patch)
    except Exception as error:
        return error


def check_run(processor, patch, expected, backend: str, holds, compiles=None) -> None:
    """
    Assert a run on a backend gives what it gave on NumPy, eagerly and piped;
    data of a dtype `holds` refuses are refused, and runs `compiles` declines
    are not compiled.
    """
    if not holds(patch.dtype):
        with pytest.raises(ParameterError):
            patch.set_backend(backend)
        return
    on_backend = patch.set_backend(backend)
    if not patch.dtype.isnative:
        # On the backend they are held in native order, as the same values;
        # compared with NumPy's run on those, since scipy's FFT refuses
        # big-endian halves.
        native = np.asarray(patch.data).astype(patch.dtype.newbyteorder("="))
        expected = _numpy_run(processor, patch.new(data=native))
    if isinstance(expected, Exception):
        with pytest.raises(type(expected)):
            processor(on_backend)
        return
    same = _COMPARE.get(processor.name)
    same = functools.partial(same, processor=processor) if same else assert_same
    eager = processor(on_backend)
    same(eager, expected, patch)
    # As the metadata of the patch on the backend state it.
    pipe = dc.Pipeline(processor)
    assert eager.dtype == pipe(on_backend.drop_data()).dtype
    same(pipe(on_backend), eager, patch)
    assert_compiled(pipe, on_backend, compiles is None or compiles(processor, patch))


def assert_compiled(pipe: dc.Pipeline, patch: dc.Patch, compiled: bool = True):
    """
    Assert a pipeline of one run was compiled and kept, or never compiled:
    run again, it is reused, or still not compiled.
    """
    info = patch.backend.cache_info()
    pipe(patch)
    assert patch.backend.cache_info()[:2] == (info.hits + compiled, info.misses)


def assert_pipeline(pipe: dc.Pipeline, patch: dc.Patch, backend: str):
    """Assert a pipeline on a backend gives what its steps give one at a time."""
    on_backend = patch.set_backend(backend)
    piped = pipe(on_backend)
    assert_same(piped, one_at_a_time(pipe, on_backend), patch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert_same(piped, pipe(patch), patch)
    assert_compiled(pipe, on_backend)


def check_plan_keys(backend: str, tags: set[str]) -> None:
    """Assert each kernel takes the baseline's keys for its operation, optional."""
    path = _SOURCE / "scripts" / "_baselines" / "plans.tsv"
    rows = [x.split("\t") for x in path.read_text("utf-8").splitlines()]
    plans = {row[0]: set(row[1:]) for row in rows}
    found = {x for x in plans if hasattr(dc.Patch, x) and ours(_processor(x), backend)}
    # Experimental operations are not patch methods, nor in the baseline.
    assert found == {x for x in tags if hasattr(dc.Patch, x)}
    for tag in found:
        kernel = _processor(tag).kernel_for(backend, backend)
        keywords = list(inspect.signature(kernel).parameters.values())[2:]
        assert {x.name for x in keywords} == plans[tag]
        assert all(x.kind is x.KEYWORD_ONLY for x in keywords)
        assert all(x.default is None for x in keywords)


def check_templates(backend: str, compiled: bool) -> None:
    """
    Assert a template of the first's shape, on other channels, runs what the
    first compiled, if compiled, and one of another shape compiles again;
    each gives NumPy's scores, not the first's.
    """
    patch = dc.get_example_patch()
    on_backend = patch.set_backend(backend)
    counts = []
    # Two of one shape, then a longer one.
    for start, time, size in [(0, 100, 50), (150, 400, 50), (0, 100, 60)]:
        cut = {"distance": slice(start, start + 100), "time": slice(time, time + size)}
        pipe = dc.Pipeline(TemplateMatch(template=on_backend.isel(**cut)))
        expected = patch.experimental.template_match(patch.isel(**cut))
        assert_same(pipe(on_backend), expected, patch)
        counts.append(np.array(on_backend.backend.cache_info()[:2]))
    hits, misses = np.diff(counts, axis=0).T
    assert hits.tolist() == [compiled, 0]
    assert misses.tolist() == [0, compiled]
