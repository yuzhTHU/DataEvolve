"""Calibrate recurrence constraints and estimate noise from separated visits."""
from ._agreement import agreement_local_trend
from ._ceiling import audit_witness, epsilon_ceiling
from ._lipschitz_ceiling import LipschitzDesign, lipschitz_ceiling
from ._nugget import fit_shells, gather_shells, shell_profile
from ._nugget_uncertainty import block_jackknife
from ._refinement import refine_ceiling
from ._resolution_ceiling import revisit_resolution_ceiling
from ._resolution_audit import hidden_resolution_audit
from ._prediction_witness import revisit_witness_audit
from ._resolution_formula import resolution_formula_bound
from ._rms import rms_ceiling
from ._support import calibrate_support, make_modulus, query_support
from ._trend_gate import gated_local_trend
from ._trend_gate_uncertainty import trend_gate_jackknife
from ._symbolic_ceiling import symbolic_r2_ceiling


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
