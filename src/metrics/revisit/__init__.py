"""Calibrate recurrence constraints and estimate noise from separated visits."""
from ._agreement import agreement_local_trend
from ._ceiling import audit_witness, epsilon_ceiling
from ._lipschitz_ceiling import LipschitzDesign, lipschitz_ceiling
from ._nugget import fit_shells, gather_shells, shell_profile
from ._nugget_uncertainty import block_jackknife
from ._refinement import refine_ceiling
from ._resolution_ceiling import revisit_resolution_ceiling
from ._resolution_formula import resolution_formula_bound
from ._rms import rms_ceiling
from ._support import calibrate_support, make_modulus, query_support
from ._trend_gate import gated_local_trend
from ._trend_gate_uncertainty import trend_gate_jackknife
from ._symbolic_ceiling import symbolic_r2_ceiling
