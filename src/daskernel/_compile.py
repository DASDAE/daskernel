"""
Compiled runs of steps, kept for reuse, for any array library which compiles.

A namespace's `run_chain` hands its steps to a `ChainCompiler` made with its
library's compile function. Nothing here imports an array library.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable, Sequence
from itertools import groupby
from typing import Any, NamedTuple


class CacheInfo(NamedTuple):
    """How a compiler's cache has been used, as `functools` reports one."""

    hits: int
    misses: int
    maxsize: int
    currsize: int


class ChainCompiler:
    """
    Run steps, compiling each run of those whose kernels compile, and keep it.

    Consecutive steps which `compiles` accepts are compiled as one function,
    keyed by each step's `key` and the signature of the data they are handed.
    Every other step runs as it is, with `Step.run`, as does a step whose key
    is None, which is not to be reused. A run which fails to compile runs a
    step at a time instead, where a real error is raised again, and is not
    kept.

    Parameters
    ----------
    compile
        Called as ``compile(chain, data, arrays)``; returns `chain` compiled,
        now or at its first call, for data and arrays like those, which it is
        called with after.
    signature
        Returns what a compiled run is specialized to of the data handed to
        it, as their shape and dtype.
    compiles
        Whether a step's kernel is one to compile: decided from the step, not
        by trying it.
    maxsize
        How many compiled runs are kept; the least recently used goes first.
    """

    def __init__(
        self,
        compile: Callable[[Callable, Any, tuple], Callable],
        signature: Callable[[Any], Hashable],
        compiles: Callable[[Any], bool],
        maxsize: int,
    ):
        self._compile = compile
        self._signature = signature
        self._compiles = compiles
        self._maxsize = maxsize
        self._runs: OrderedDict[Hashable, Callable] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = self._misses = 0

    def run(self, steps: Sequence, data: Any, hold: Callable[[Any], Any]) -> Any:
        """
        Return the steps run on data, compiled where their kernels compile.

        `hold` makes what a run or a step returns one of the backend's
        arrays, as `from_array` does.
        """
        for compiled, group in groupby(steps, key=self._compiled):
            run = self._run if compiled else _each
            data = run(list(group), data, hold)
        return data

    def cache_info(self) -> CacheInfo:
        """Return the hits, misses, most kept and now kept, of compiled runs."""
        with self._lock:
            return CacheInfo(self._hits, self._misses, self._maxsize, len(self._runs))

    def cache_clear(self) -> None:
        """Forget every compiled run, and the counts."""
        with self._lock:
            self._runs.clear()
            self._hits = self._misses = 0

    def _compiled(self, step) -> bool:
        """Whether a step is compiled: its kernel compiles, and it has a key."""
        return self._compiles(step) and step.key is not None

    def _run(self, steps, data, hold):
        """Return steps run as one compiled function, compiled now if not kept."""
        key = (tuple(x.key for x in steps), self._signature(data))
        arrays = tuple(x.arrays for x in steps)
        with self._lock:
            compiled = self._runs.get(key)
            if compiled is None:
                self._misses += 1
            else:
                self._hits += 1
                self._runs.move_to_end(key)
        if compiled is not None:
            return hold(compiled(data, arrays))
        try:
            compiled = self._compile(_chain(steps), data, arrays)
            # Called here, since a library may compile at the first call.
            out = compiled(data, arrays)
        except Exception:
            return _each(steps, data, hold)
        with self._lock:
            self._runs[key] = compiled
            while len(self._runs) > self._maxsize:
                self._runs.popitem(last=False)
        return hold(out)


def _chain(steps) -> Callable:
    """Return steps as one function of the data and of each step's arrays."""

    def chain(data, arrays):
        for step, held in zip(steps, arrays, strict=True):
            data = step.run(data, held)
        return data

    return chain


def _each(steps, data, hold):
    """Return the steps run one at a time, as `ArrayBackend.run_chain` does."""
    for step in steps:
        data = hold(step.run(data))
    return data
