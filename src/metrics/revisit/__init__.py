"""Calibrate recurrence constraints and estimate noise from separated visits."""
from ._ceiling import audit_witness, epsilon_ceiling
from ._nugget import fit_shells, gather_shells, shell_profile
from ._nugget_uncertainty import block_jackknife
from ._refinement import refine_ceiling
from ._rms import rms_ceiling
from ._support import calibrate_support, make_modulus, query_support
