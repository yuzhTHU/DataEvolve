"""Wall-clock deadlines for single Linux workers, including native code."""

import logging
import math
import multiprocessing as mp
import pickle
import signal
import tempfile
from threading import current_thread, main_thread
from time import monotonic

logger = logging.getLogger(__name__)


def timeout_seconds(value):
    if value is None:
        return None
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("timeout must be positive and finite")
    return seconds


def _start_worker(worker):
    # CPython can discard KeyboardInterrupt raised inside a logging at-fork hook.
    # Let start() register the child first so the caller can always reap it.
    if current_thread() is not main_thread() or signal.getsignal(signal.SIGINT) != signal.default_int_handler:
        worker.start()
        return
    interrupted = False

    def defer_interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, defer_interrupt)
    try:
        worker.start()
    finally:
        signal.signal(signal.SIGINT, signal.default_int_handler)
    if interrupted:
        raise KeyboardInterrupt


def _compute(result, function, args, kwargs, worker_error, interrupt_handler):
    if interrupt_handler is not None:
        signal.signal(signal.SIGINT, interrupt_handler)
    try:
        value = function(*args, **kwargs)
        pickle.dump((True, value), result, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as exc:
        result.seek(0)
        try:
            pickle.dump((False, exc), result)
        except Exception:
            result.seek(0)
            pickle.dump((False, worker_error(f"{type(exc).__name__}: {exc}")), result)
    result.flush()


def run_bounded(kind, timeout_error, worker_error, function, *args, timeout, name, **kwargs):
    """Fork to share the read-only input. Kill and reap the worker on timeout or Ctrl+C."""
    seconds = timeout_seconds(timeout)
    if seconds is None:
        return function(*args, **kwargs)
    name = name or getattr(function, "__name__", type(function).__name__)
    logger.debug("开始%s %s，时限 %g 秒", "指标" if kind == "metric" else "操作", name, seconds)
    deadline = monotonic() + seconds
    # A file also accommodates array-valued metrics without blocking a full IPC pipe.
    with tempfile.TemporaryFile() as result:
        worker = mp.get_context("fork").Process(target=_compute, args=(result, function, args, kwargs, worker_error,
                                                                        signal.getsignal(signal.SIGINT)))
        try:
            _start_worker(worker)
            worker.join(max(0, deadline - monotonic()))
            if worker.is_alive():
                message = f"{kind} {name!r} timed out after {seconds:g} seconds"
                logger.warning(message)
                raise timeout_error(message)
            if worker.exitcode != 0:
                raise worker_error(f"{kind} {name!r} worker exited with code {worker.exitcode}")
            result.seek(0)
            try:
                ok, value = pickle.load(result)
            except EOFError as exc:
                raise worker_error(f"{kind} {name!r} worker returned no result") from exc
        finally:
            if worker.pid is not None:
                if worker.is_alive():
                    worker.kill()
                worker.join()
            worker.close()
    if not ok:
        raise value
    return value
