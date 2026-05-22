# mem_worker.py
"""Background memory worker for asynchronous summarization & promotion.

This module provides a single-threaded background worker that processes
memory-related tasks sequentially to avoid race conditions on JSON files
and Neo4j writes.
"""

from __future__ import annotations
import threading
import queue
import traceback
from typing import Callable, Optional


class MemTask:
    """A unit of work for the memory pipeline.

    Attributes:
        name (str): A human-readable task name (for logging / debugging).
        fn (Callable): The function to execute (no arguments).
        must_finish (bool): If True, callers may wait on `done` to ensure completion.
        done (threading.Event): Signals completion of the task.
        exc (Optional[BaseException]): Captured exception, if any.
    """

    def __init__(self, name: str, fn: Callable, *, must_finish: bool = False) -> None:
        self.name = name
        self.fn = fn
        self.must_finish = must_finish
        self.done = threading.Event()
        self.exc: Optional[BaseException] = None

    def run(self) -> None:
        """Execute the task function and record any exceptions."""
        try:
            self.fn()
        except BaseException as e:  # noqa: BLE001 - we want to capture all exceptions
            self.exc = e
        finally:
            self.done.set()


class BackgroundMemWorker:
    """A single-threaded worker that serializes memory tasks.

    Methods:
        start(): Start the worker thread (idempotent).
        submit(task): Enqueue a MemTask for execution.
    """

    def __init__(self) -> None:
        self._q: "queue.Queue[MemTask]" = queue.Queue()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._started = False

    def start(self) -> None:
        """Start the worker thread if not already started."""
        if not self._started:
            self._started = True
            self._t.start()

    def submit(self, task: MemTask) -> MemTask:
        """Enqueue a task for execution.

        Args:
            task (MemTask): The task to enqueue.

        Returns:
            MemTask: The same task instance for optional waiting / inspection.
        """
        self._q.put(task)
        return task

    def _loop(self) -> None:
        """Worker loop that processes tasks sequentially."""
        while True:
            task: MemTask = self._q.get()
            try:
                task.run()
            except Exception:
                traceback.print_exc()
            finally:
                self._q.task_done()
