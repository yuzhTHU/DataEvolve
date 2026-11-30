"""Estimate a population R² ceiling from separated training visits and audit its assumptions."""
from .achievable import formula_r2_bound
from .explicit import explicit_formula_floor
from .resolution import revisit_resolution_ceiling
from .hidden_layer import hidden_resolution_audit
from .witness import revisit_witness_audit
from .formula_bound import resolution_formula_bound


def assess_revisit_ceiling(x, y, *, block=256, confidence=.95):
    """Report visible-scale evidence and a separate held-block prediction challenge.

    screened_upper keeps the conditional cap unless a check contradicts it or
    cannot run. conservative_upper also abstains when visible evidence is
    inconclusive. Both are conditional beyond the observed resolutions. The two
    diagnostics use marginal one-sided limits; no joint confidence is asserted.
    """
    hidden = hidden_resolution_audit(x, y, block=block, confidence=confidence)
    witness = revisit_witness_audit(x, y, block=block, confidence=confidence)
    if witness["detected"]:
        status = "predictor_challenges_tail"
    elif hidden["status"] == "contradicted":
        status = "visible_layer_missed"
    elif witness["detected"] is None or hidden["status"] == "unavailable":
        status = "unavailable"
    else:
        status = hidden["status"]
    retain = status in ("supported", "inconclusive")
    return dict(status=status, conditional_upper=hidden["base_upper"],
                screened_upper=hidden["base_upper"] if retain else 1.,
                conservative_upper=hidden["base_upper"] if status == "supported" else 1.,
                hidden=hidden, witness=witness)
