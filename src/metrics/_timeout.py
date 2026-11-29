"""Wall-clock limits for scalar metrics and diagnostic reports."""

from ..utils.deadline import run_bounded, timeout_seconds

DEFAULT_METRIC_TIMEOUT = 60.0


class MetricTimeout(TimeoutError):
    pass


class MetricWorkerError(ValueError):
    """The worker exited before it could return a result."""


def metric_error(exc):
    message = " ".join(str(exc).splitlines()) or type(exc).__name__
    return f"计算超时（{message}）" if isinstance(exc, TimeoutError) else message


def run_metric(function, *args, timeout=DEFAULT_METRIC_TIMEOUT, name=None, **kwargs):
    return run_bounded("metric", MetricTimeout, MetricWorkerError, function, *args,
                       timeout=timeout, name=name, **kwargs)
