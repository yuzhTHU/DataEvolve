"""Five prespecified two-coordinate views of the same continuous recording."""

import numpy as np
from scipy.signal import lfilter

from src.core import load_brain_neuron_data
from src.operations import causal_narrowband


def _population_means(recording, split):
    """Scan contiguous frame blocks once and accumulate in float64."""
    means = np.empty((recording.time_num, 3), dtype=np.float64)
    for start in range(0, len(means), 128):
        stop = min(len(means), start + 128)
        block = recording.data[start:stop]
        means[start:stop, 0] = block.mean(axis=1, dtype=np.float64)
        means[start:stop, 1] = block.mean(axis=1, dtype=np.float64, where=split)
        means[start:stop, 2] = block.mean(axis=1, dtype=np.float64, where=~split)
    return means[:, :1], means[:, 1:]


def build_variants(data_dir, train_slice):
    """Return raw-unit state matrices and per-variant, JSON-serializable provenance."""
    recording = load_brain_neuron_data(data_dir)
    if recording.shape != (28801, 62130) or len(recording.segments) != 1:
        raise ValueError("This comparison requires the full, single continuous recording.")
    coordinate = "coords_2d_x"
    positions = recording.node_info[coordinate].to_numpy()
    if not np.isfinite(positions).all():
        raise ValueError("The two coordinate groups require finite node positions.")
    median = float(np.median(positions))
    split = positions <= median
    whole, spatial = _population_means(recording, split)

    common = dict(input_shape=list(recording.shape), sampling_rate_hz=recording.sampling_rate)
    group_step = dict(op="group_mean", coordinate=coordinate, median=median,
                      groups=["x <= median", "x > median"],
                      node_counts=[int(split.sum()), int((~split).sum())])
    spatial_columns = ["mean_x_le_median", "mean_x_gt_median"]
    states = {"spatial_raw": spatial}
    metadata = {"spatial_raw": dict(**common, steps=[group_step], state_columns=spatial_columns)}

    decay = 2.0 ** (-1 / 8)
    # Filtering deviations makes the first output the measured initial state.
    states["spatial_ewma8"] = spatial[0] + lfilter([1-decay], [1, -decay],
                                                    spatial - spatial[0], axis=0)
    metadata["spatial_ewma8"] = dict(**common, state_columns=spatial_columns,
        steps=[group_step, dict(op="causal_ewma", half_life_frames=8,
                                decay=decay, initial_state="first observation")])

    for name, period, half_life, stages in (("nb32_h8", 32, 8, 2), ("nb32_h32", 32, 32, 2),
                                            ("shear_nb120", 120, 50, 4)):
        band = causal_narrowband(whole, period=period, half_life=half_life, stages=stages)
        steps = [dict(op="node_mean"), dict(op="causal_narrowband", period=period,
                                            half_life=half_life, stages=stages)]
        columns = ["real", "imag"]
        if name == "shear_nb120":
            training = band[train_slice]
            center, scale = training.mean(axis=0), training.std(axis=0)
            u, v = ((band - center) / scale).T
            band = np.column_stack([u, v + u**2])
            columns = ["u", "v_plus_u_squared"]
            steps.append(dict(op="standardize_then_shear", coefficient=1, center=center.tolist(),
                              scale=scale.tolist(), ddof=0, train_frames=[train_slice.start, train_slice.stop],
                              map=["u", "v + u**2"]))
        states[name] = band
        metadata[name] = dict(**common, steps=steps, state_columns=columns)
    return states, metadata
