"""Neural activity with positional node and frame metadata."""

from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class BrainNeuronData:
    """A (time, nodes) recording. Each break is the first row of a new continuous run."""

    data: np.ndarray
    node_info: pd.DataFrame
    time_info: pd.DataFrame
    sampling_rate: float | None = None
    data_description: str = ""
    breaks: tuple[int, ...] = ()

    def __post_init__(self):
        if self.data.ndim != 2 or self.node_num == 0 or self.data.dtype.kind not in "biuf":
            raise ValueError("data must be a real (time, nodes) matrix with at least one node")
        if self.sampling_rate is not None and not (np.isfinite(self.sampling_rate) and self.sampling_rate > 0):
            raise ValueError("sampling_rate must be positive and finite, or None")
        for name, table, size in (("time_info", self.time_info, self.time_num),
                                  ("node_info", self.node_info, self.node_num)):
            if not isinstance(table, pd.DataFrame) or len(table) != size:
                raise ValueError(f"{name} must be a DataFrame with {size} rows")
        if self.breaks and (not all(isinstance(i, (int, np.integer)) for i in self.breaks)
                            or any(a >= b for a, b in pairwise((0, *self.breaks, self.time_num)))):
            raise ValueError("breaks must be increasing row positions strictly inside the recording")

    @classmethod
    def from_array(cls, data):
        """Wrap unlabeled activity with positional frame and node indices."""
        x = np.asarray(data)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2:
            raise ValueError("expected a time series or (time, nodes) matrix")
        return cls(x, pd.DataFrame(index=pd.RangeIndex(x.shape[1])), pd.DataFrame(index=pd.RangeIndex(len(x))))

    @property
    def time_num(self):
        return self.data.shape[0]

    @property
    def node_num(self):
        return self.data.shape[1]

    @property
    def shape(self):
        return self.data.shape

    def with_data(self, data, **metadata):
        """Return a new recording, supplying aligned annotations for axes that change."""
        return replace(self, data=data, **metadata)

    def summary(self):
        """Compact context about the input axes for prompts and experiment reports."""
        context = {"sampling_rate_hz": self.sampling_rate, "data_description": self.data_description,
                   "node_info_columns": self.node_info.columns.tolist(), "time_info_columns": self.time_info.columns.tolist(),
                   "node_index_names": list(self.node_info.index.names), "time_index_names": list(self.time_info.index.names),
                   "continuous_runs": len(self.segments)}
        if "stimuli" in self.time_info:
            context["states"] = self.time_info["stimuli"].dropna().unique().tolist()
        return context

    @property
    def segments(self):
        """Slices of the retained matrix in acquisition order."""
        return tuple(slice(a, b) for a, b in pairwise((0, *self.breaks, self.time_num)) if a < b)

    def select_frames(self, key):
        """Select frames in acquisition order, preserving breaks and marking newly opened gaps."""
        positions = np.atleast_1d(np.arange(self.time_num)[key])
        distances = np.diff(positions)
        if np.any(distances <= 0):
            raise ValueError("selected frames must be in increasing order")
        breaks = np.flatnonzero((distances != 1) | np.isin(positions[1:], self.breaks)) + 1
        key = positions
        if len(positions) and positions[-1] - positions[0] + 1 == len(positions):
            key = slice(positions[0], positions[-1] + 1)
        return replace(self, data=self.data[key], time_info=self.time_info.iloc[key], breaks=tuple(breaks))

    def select_nodes(self, key):
        """Select node columns and their annotation rows by position."""
        if isinstance(key, slice):
            values = self.data[:, key]
        else:
            key = np.atleast_1d(np.arange(self.node_num)[key])
            # Gather along contiguous input rows and keep those rows contiguous for scoring.
            values = np.take(self.data, key, axis=1) if self.data.flags.c_contiguous else self.data[:, key]
        return replace(self, data=values, node_info=self.node_info.iloc[key])

    def map_segments(self, transform, *, node_info=None):
        """Apply a frame-count-preserving transform to each continuous slice."""
        nodes = self.node_info if node_info is None else node_info
        parts = []
        for s in self.segments:
            part = np.asarray(transform(s))
            if part.shape != (s.stop - s.start, len(nodes)):
                raise ValueError("segment transform must preserve frame count and match the output node_info")
            parts.append(part)
        if not parts:
            values = np.empty((0, len(nodes)), dtype=self.data.dtype)
        else:
            values = parts[0] if len(parts) == 1 else np.concatenate(parts)
        return replace(self, data=values, node_info=nodes)


def load_brain_neuron_data(data_dir: str | Path, *, sampling_rate=None, data_description=None) -> BrainNeuronData:
    """Memory-map data.npy and load the positional metadata tables available beside it."""
    directory = Path(data_dir).resolve()
    if directory == (Path(__file__).resolve().parents[2] / "data/processed").resolve():
        if sampling_rate is None:
            sampling_rate = 4.146313525  # Estimated from the video synchronisation pulses.
        if data_description is None:
            data_description = "Mouse whole-brain activity traces with EEG sleep-state annotations."
    data = np.load(directory / "data.npy", mmap_mode="r", allow_pickle=False)
    if data.ndim != 2:
        raise ValueError("data.npy must have shape (time, nodes)")
    recording = BrainNeuronData.from_array(data)

    def read_axis(name, default):
        path = directory / name
        if not path.exists():
            return default
        table = pd.read_csv(path)
        if table.columns[0] == "Unnamed: 0":
            table = table.set_index("Unnamed: 0").rename_axis(None)
        return table

    return replace(recording, node_info=read_axis("node_info.csv", recording.node_info),
                   time_info=read_axis("time_info.csv", recording.time_info),
                   sampling_rate=sampling_rate, data_description=data_description or "")
