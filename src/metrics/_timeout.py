"""Wall-clock limits for search metrics on Linux, including native numerical code."""

import logging
import math
import multiprocessing as mp
import pickle
import tempfile
from time import monotonic

DEFAULT_METRIC_TIMEOUT = 60.0
logger = logging.getLogger(__name__)


class MetricTimeout(TimeoutError):
    pass


class MetricWorkerError(ValueError):
    """The worker exited before it could return a result."""


def timeout_seconds(value):
    if value is None:
        return None
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("metric timeout must be positive and finite")
    return seconds


def _compute(result, function, args, kwargs):
    try:
        value = function(*args, **kwargs)
        pickle.dump((True, value), result, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as exc:
        result.seek(0)
        try:
            pickle.dump((False, exc), result)
        except Exception:
            result.seek(0)
            pickle.dump((False, MetricWorkerError(f"{type(exc).__name__}: {exc}")), result)
    result.flush()


def run_metric(function, *args, timeout=DEFAULT_METRIC_TIMEOUT, name=None, **kwargs):
    """Fork to share the read-only input. Kill and reap the worker on timeout or Ctrl+C."""
    seconds = timeout_seconds(timeout)
    if seconds is None:
        return function(*args, **kwargs)
    name = name or getattr(function, "__name__", type(function).__name__)
    logger.info("开始指标 %s，时限 %g 秒", name, seconds)
    deadline = monotonic() + seconds
    # A file also accommodates array-valued metrics without blocking a full IPC pipe.
    with tempfile.TemporaryFile() as result:
        worker = mp.get_context("fork").Process(target=_compute, args=(result, function, args, kwargs))
        try:
            worker.start()
            worker.join(max(0, deadline - monotonic()))
            if worker.is_alive():
                message = f"metric {name!r} timed out after {seconds:g} seconds"
                logger.warning(message)
                raise MetricTimeout(message)
            if worker.exitcode != 0:
                raise MetricWorkerError(f"metric {name!r} worker exited with code {worker.exitcode}")
            result.seek(0)
            try:
                ok, value = pickle.load(result)
            except EOFError as exc:
                raise MetricWorkerError(f"metric {name!r} worker returned no result") from exc
        finally:
            if worker.pid is not None:
                if worker.is_alive():
                    worker.kill()
                worker.join()
            worker.close()
    if not ok:
        raise value
    return value
