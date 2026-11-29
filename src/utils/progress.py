"""Periodically log the current phase of a long-running task."""

import logging
from contextlib import contextmanager
from math import isfinite
from threading import TIMEOUT_MAX, Event, Thread
from time import monotonic


@contextmanager
def report_progress(initial_phase, *, interval=30, logger=None):
    """Yield a function that updates the phase and resets its elapsed time.

    The interval is in seconds. Each tick logs the latest phase at INFO.
    Pass a logger to route messages through the caller's logging configuration.
    """
    if not isfinite(interval) or not 0 < interval <= TIMEOUT_MAX:
        raise ValueError(f"interval must be positive and at most {TIMEOUT_MAX:g} seconds")
    if logger is None:
        logger = logging.getLogger(__name__)
    stopped = Event()
    phase = (initial_phase, monotonic())

    def update(message):
        nonlocal phase
        phase = (message, monotonic())
        logger.debug("%s", message)

    def report():
        while not stopped.wait(interval):
            message, started = phase
            logger.info("进行中  |  %s  |  当前步骤已用 %.0f 秒", message, monotonic() - started)

    monitor = Thread(target=report, name="progress-reporter", daemon=True)
    monitor.start()
    try:
        yield update
    finally:
        stopped.set()
        monitor.join()
