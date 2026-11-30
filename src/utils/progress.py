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

    Report a phase at INFO only after it has lasted a full interval. Zero disables ticks.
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
        delay = interval
        while not stopped.wait(delay):
            message, started = phase
            elapsed = monotonic() - started
            if elapsed < interval:
                delay = interval - elapsed
                continue
            duration = f"{elapsed:.0f}" if elapsed >= 1 else f"{elapsed:.2g}"
            logger.info("%s，已用 %s 秒", message, duration)
            delay = interval

    monitor = Thread(target=report, name="progress-reporter", daemon=True)
    monitor.start()
    try:
        yield update
    finally:
        stopped.set()
        monitor.join()
