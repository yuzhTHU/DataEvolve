"""Four causal, fixed-parameter views for the prospective recurrence and PySR comparison."""
import numpy as np

from src.core import load_brain_neuron_data


SPEC = {
    "global_delay8": {
        "state_columns": ["population_mean", "population_mean_lag8"],
        "definition": "x[t]=(m[t],m[max(0,t-8)]); m[t] is the mean over all nodes at frame t",
        "history_frames": 8,
        "initialization": "repeat the first frame for unavailable history",
    },
    "population_moments": {
        "state_columns": ["population_mean", "population_sd"],
        "definition": "x[t]=(m[t], sqrt(mean_nodes((activity[t]-m[t])**2))); ddof=0",
        "history_frames": 0,
    },
    "trailing_level_slope25": {
        "state_columns": ["trailing_mean_25", "half_window_fitted_change"],
        "definition": "on m[t-24:t+1], first coordinate is the arithmetic mean; second is 12 times the least-squares slope on offsets -12,...,12",
        "history_frames": 24,
        "initialization": "repeat the first frame for unavailable history",
    },
    "spatial_dipole_xy": {
        "state_columns": ["high_x_minus_low_x_mean", "high_y_minus_low_y_mean"],
        "definition": "for each axis coords_2d_x/y independently, mean(activity of nodes > coordinate median) minus mean(activity of nodes <= coordinate median), in each frame",
        "history_frames": 0,
        "groups": "formed from fixed node coordinates only",
    },
}
CASES = tuple(SPEC)


def _states(activity, positions):
    """Read consecutive frame blocks once; all reductions and outputs use float64."""
    n, nodes = activity.shape
    positions = np.asarray(positions, dtype=np.float64)
    if positions.shape != (nodes, 2) or not np.isfinite(positions).all():
        raise ValueError("Expected two finite anatomical coordinates per node")
    medians = np.median(positions, axis=0)
    high = positions > medians
    n_high = high.sum(axis=0)
    n_low = nodes - n_high
    if np.any(n_high == 0) or np.any(n_low == 0):
        raise ValueError("Both median-split node groups must be nonempty on each axis")
    contrasts = high / n_high - (~high) / n_low
    m = np.empty(n)
    sd = np.empty(n)
    dipole = np.empty((n, 2))
    for start in range(0, n, 128):
        sl = slice(start, min(start+128, n))
        frames = np.asarray(activity[sl], dtype=np.float64)
        m[sl] = frames.mean(axis=1)
        deviations = frames - m[sl, None]
        sd[sl] = np.sqrt(np.einsum("ij,ij->i", deviations, deviations) / nodes)
        dipole[sl] = deviations @ contrasts

    history = np.pad(m, (24, 0), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(history, 25)
    offsets = np.arange(-12, 13, dtype=np.float64)
    change = windows @ offsets * (12.0 / (offsets @ offsets))
    delay = m[np.maximum(0, np.arange(n)-8)]
    states = {
        "global_delay8": np.column_stack((m, delay)),
        "population_moments": np.column_stack((m, sd)),
        "trailing_level_slope25": np.column_stack((windows.mean(axis=1), change)),
        "spatial_dipole_xy": dipole,
    }
    spatial = {"median_by_axis": medians.tolist(), "high_nodes_by_axis": n_high.tolist(),
               "low_nodes_by_axis": n_low.tolist(), "axes": ["coords_2d_x", "coords_2d_y"]}
    return states, spatial


def build_variants(data_dir):
    """Construct the registered two-dimensional trajectories on the reference recording."""
    recording = load_brain_neuron_data(data_dir)
    if recording.shape != (28801, 62130) or len(recording.segments) != 1:
        raise ValueError("Expected the complete single-segment recording used for the comparison")
    coords = recording.node_info[["coords_2d_x", "coords_2d_y"]].to_numpy()
    states, spatial = _states(recording.data, coords)
    common = dict(input_shape=list(recording.shape), sampling_rate_hz=recording.sampling_rate,
                  units="activity trace units in both coordinates", arithmetic="float64",
                  timing="aligned to the current frame; no later frames used")
    metadata = {name: dict(**common, **spec) for name, spec in SPEC.items()}
    metadata["spatial_dipole_xy"].update(spatial)
    return states, metadata
