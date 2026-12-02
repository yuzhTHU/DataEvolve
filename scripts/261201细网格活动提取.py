"""Build four disjoint node replicates of cortical activity on nested spatial grids."""

import argparse
from datetime import datetime
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core import load_brain_neuron_data
from src.operations.spatial import spatial_bin_ids
from src.utils import write_json

FINE_GRID = 16
REPLICATES = 4
GRID_SIZES = (4, 8, FINE_GRID)
MIN_NODES_PER_REPLICATE = 20


def make_atom_layout(meta, seed):
    coords = meta[["coords_2d_x", "coords_2d_y"]].to_numpy()
    region_names, atlas = np.unique(meta["acs"].to_numpy(dtype=str), return_inverse=True)
    cell = spatial_bin_ids(coords, FINE_GRID)
    strata = atlas * FINE_GRID**2 + cell
    replicas = np.empty(len(cell), dtype=np.intp)
    rng = np.random.default_rng(seed)
    for stratum in np.unique(strata):
        chosen = rng.permutation(np.flatnonzero(strata == stratum))
        replicas[chosen] = (np.arange(len(chosen)) + rng.integers(REPLICATES)) % REPLICATES
    encoded = strata * REPLICATES + replicas
    order = np.argsort(encoded, kind="stable")
    atom, lengths = np.unique(encoded, return_counts=True)
    offsets = np.r_[0, np.cumsum(lengths[:-1])]
    region = atom // (FINE_GRID**2 * REPLICATES)
    ix, iy = np.divmod(atom // REPLICATES % (FINE_GRID**2), FINE_GRID)
    partitions = atom % REPLICATES
    keys = {"atlas": (region_names, region)}
    for n in GRID_SIZES:
        coordinates = np.arange(n**2)
        names = [f"x{x:02d}_y{y:02d}" for x, y in zip(coordinates//n,coordinates%n)]
        keys[f"grid{n}"] = (names, (ix*n//FINE_GRID)*n + iy*n//FINE_GRID)
    layout = {}
    for name, (names, indices) in keys.items():
        group = indices * REPLICATES + partitions
        counts = np.bincount(group, weights=lengths, minlength=len(names)*REPLICATES).astype(int)
        counts = counts.reshape(-1, REPLICATES)
        kept = counts.min(axis=1) >= MIN_NODES_PER_REPLICATE
        layout[name] = (np.asarray(names)[kept], group, counts, kept)
    return order, offsets, layout


def extract(recording, seed, destination, *, include_dispersion):
    order, offsets, layout = make_atom_layout(recording.node_info, seed)
    traces = {name: np.empty((recording.time_num, len(info[0]), REPLICATES),dtype=np.float32)
              for name, info in layout.items()}
    spread = {key:np.empty_like(values) for key,values in traces.items()} if include_dispersion else {}
    for start in range(0,recording.time_num,128):
        stop=min(start+128,recording.time_num)
        source = recording.data[start:stop, :][:,order]
        atoms = np.add.reduceat(source, offsets, axis=1, dtype=np.float64)
        if include_dispersion:
            atoms_sq = np.add.reduceat(np.square(source, dtype=np.float64), offsets, axis=1, dtype=np.float64)
        for key, (_,group,counts,kept) in layout.items():
            merged = np.empty((len(atoms),counts.size),dtype=np.float64)
            for i, frame in enumerate(atoms):
                merged[i] = np.bincount(group,weights=frame,minlength=counts.size)
            merged = merged.reshape(-1,len(kept),REPLICATES)
            mean = merged[:,kept] / counts[kept]
            traces[key][start:stop] = mean
            if include_dispersion:
                square_sum = np.empty((len(atoms),counts.size),dtype=np.float64)
                for i, frame in enumerate(atoms_sq):
                    square_sum[i] = np.bincount(group,weights=frame,minlength=counts.size)
                second = square_sum.reshape(-1,len(kept),REPLICATES)[:,kept]/counts[kept]
                spread[key][start:stop] = np.log(np.maximum(second - mean**2, 1e-12))/2
        if start%4096 == 0:
            print("Frames", stop, "/", recording.time_num, flush=True)
    names = {f"names_{key}": info[0] for key,info in layout.items()}
    counts = {f"counts_{key}": info[2][info[3]] for key,info in layout.items()}
    np.savez(destination / "replicates.npz", **traces, **names, **counts,
             **{f"spread_{key}": values for key, values in spread.items()})
    write_json(destination / "dimensions.json",{key:list(data.shape) for key,data in traces.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=ROOT/"data/processed")
    parser.add_argument("--seed",type=int,default=261202)
    parser.add_argument("--dispersion",action="store_true",help="Also record within-bin log standard deviations")
    args=parser.parse_args()
    data=load_brain_neuron_data(args.data_dir)
    out=ROOT/"results/scripts"/Path(__file__).stem/datetime.now().strftime("%y%m%d-%H%M%S-%f-grid")
    out.mkdir(parents=True)
    write_json(out/"config.json",dict(data_dir=str(args.data_dir.resolve()),seed=args.seed,frame_count=data.time_num,
                                     sample_rate=data.sampling_rate,grid_sizes=GRID_SIZES,replicates=REPLICATES,
                                     min_nodes_per_replicate=MIN_NODES_PER_REPLICATE,dispersion=args.dispersion))
    print(out,flush=True)
    extract(data,args.seed,out,include_dispersion=args.dispersion)
    print("Saved",out/"replicates.npz",flush=True)


if __name__=="__main__":
    main()
