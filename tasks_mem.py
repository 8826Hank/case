# tasks_mem.py
"""Memory tasks for summarization and promotion (APIVer).

Each task function returns a parameterless callable that performs the job
when invoked by the background worker. We instantiate IntermediateTermMem
and perform Neo4j writes inside the job to avoid cross-thread resource sharing.
"""

from __future__ import annotations
from typing import Callable
from mem_lib.intermediate_term_apiver import IntermediateTermMem
from mem_lib import long_term_apiver as lt


def summarize_task(*, fetch_size: int, pool_size: int, verbose: bool = False) -> Callable[[], None]:
    """Create a job that summarizes recent short-term memory into intermediate memory.

    Args:
        fetch_size: Number of recent short-term items to include.
        pool_size: Max pool size for intermediate-term memory.
        verbose: Whether to print debug logs inside the task.

    Returns:
        A zero-argument callable that performs the summarization when called.
    """
    def _job() -> None:
        inter = IntermediateTermMem()
        recent = IntermediateTermMem.load_short_mem(fetch_size=fetch_size)
        if not recent:
            if verbose:
                print("[summarize_task] No recent short-term items; skipping.")
            return
        summary = inter.scoring(recent, verbose=verbose)
        inter.save(summary, pool_size=pool_size)
        if verbose:
            print("[summarize_task] Saved summary to intermediate memory.")
    return _job


def promote_task(*, punishment: int = 1, verbose: bool = False) -> Callable[[], None]:
    """Create a job that promotes one intermediate memory item to the KG via DUF.

    Args:
        punishment: DUF punishment parameter.
        verbose: Whether to print debug logs inside the task.

    Returns:
        A zero-argument callable that performs DUF and converts the selected
        item to the knowledge graph, then deletes it from intermediate memory.
    """
    def _job() -> None:
        inter = IntermediateTermMem()
        sim = inter.search_all_mems()
        if not sim:
            if verbose:
                print("[promote_task] No intermediate memories; skipping.")
            return
        duf = inter.DUF(similarity_results=sim, punishment=punishment, verbose=verbose)
        idx = duf.index(max(duf))
        lt.convert2graph(index=idx, verbose=verbose)
        inter.delete(idx, verbose=verbose)
        if verbose:
            print(f"[promote_task] Promoted index {idx} to KG and deleted from intermediate memory.")
    return _job
