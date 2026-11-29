"""Periodically log the current phase of a long-running task."""

import logging
from contextlib import contextmanager
from math import isfinite
from threading import TIMEOUT_MAX, Event, Thread
from time import monotonic


DEFAULT_PROGRESS_INTERVAL = 30


def progress_interval(value):
    """Convert a duration in seconds to a valid reporting interval."""
    seconds = float(value)
    if not isfinite(seconds) or not 0 <= seconds <= TIMEOUT_MAX:
        raise ValueError(f"interval must be nonnegative and at most {TIMEOUT_MAX:g} seconds")
    return seconds


@contextmanager
def report_progress(initial_phase, *, interval=DEFAULT_PROGRESS_INTERVAL, logger=None):
    """Yield a function that updates the phase and resets its elapsed time.

    The interval is in seconds. Each tick logs the latest phase at INFO. Zero disables ticks.
    Pass a logger to route messages through the caller's logging configuration.
    """
    interval = progress_interval(interval)
    if logger is None:
        logger = logging.getLogger(__name__)
    phase = (initial_phase, monotonic())

    def update(message):
        nonlocal phase
        phase = (message, monotonic())
        logger.debug("%s", message)

    if interval == 0:
        yield update
        return

    stopped = Event()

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
