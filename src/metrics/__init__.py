"""Dynamics and information metrics on continuous (time, variables) segments."""

from ._timeout import MetricTimeout, run_metric
from .geometry import (
    correlation_dimension,
    correlation_sum,
    divergence_curve,
    finite_size_lyapunov,
    lyapunov_exponent,
    recurrence_stats,
    kaplan_glass,
)
from .information import (
    conditional_entropy,
    markov_error,
    spectral_entropy,
    state_entropy,
)
from .lipschitz import lipschitz_slope_interval
from .llm_review import llm_review
from .neighbors import (
    delay_embed,
    false_nearest_neighbors,
    increment_r2,
    pecora_continuity,
    prediction_errors,
    wayland
)
from .state_predictability import state_increment_r2
from .stochastic import (
    conditional_moments,
    innovation_residuals,
    quadratic_variation,
    residual_correlations,
    structure_function
)
from .surrogates import (
    surrogate,
    surrogate_test
)
