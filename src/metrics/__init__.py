"""Dynamics and information metrics on continuous (time, variables) segments."""

from .runtime import MetricTimeout, run_metric
from .geometry import (
    correlation_dimension,
    correlation_sum,
    divergence_curve,
    finite_size_lyapunov,
    lyapunov_exponent,
    recurrence_stats,
)
from .information import (
    conditional_entropy,
    markov_error,
    spectral_entropy,
    state_entropy,
)
from .kaplan_glass import kaplan_glass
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
from .predictability import assess_revisit_ceiling, explicit_formula_floor, formula_r2_bound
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
