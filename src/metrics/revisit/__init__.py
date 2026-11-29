"""Calibrate multiscale recurrence constraints and audit them on a later design."""
from ._ceiling import audit_witness, epsilon_ceiling
from ._refinement import refine_ceiling
from ._rms import rms_ceiling
from ._support import calibrate_support, make_modulus, query_support
