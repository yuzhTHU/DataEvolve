"""Local linear prediction on a compact nearest-neighbour neighbourhood."""
import numpy as np
from scipy.spatial import cKDTree


def local_linear(x_pilot, y_pilot, x_query):
    """Use a compactly truncated Gaussian on k neighbours, with query-centred slopes."""
    k = min(len(x_pilot), max(x_pilot.shape[1]+1, int(np.ceil(np.sqrt(len(x_pilot))))))
    tree = cKDTree(x_pilot)
    pred = np.empty((len(x_query), y_pilot.shape[1]))
    cond, radius = [], []
    rank_loss = 0
    for start in range(0, len(x_query), 256):
        rows = x_query[start:start+256]
        distance, ids = tree.query(rows, k=k)
        for j, (q, d, ix) in enumerate(zip(rows, distance, ids)):
            h = d[-1]
            radius.append(h)
            if h == 0:
                pred[start+j] = y_pilot[ix].mean(axis=0)
                rank_loss += 1
                continue
            design = np.column_stack((np.ones(k), (x_pilot[ix]-q)/h))
            # Kernel sd is h/2. Its square root weights the least-squares residuals.
            root_weight = np.exp(-(d/h)**2)
            coef, _, rank, singular = np.linalg.lstsq(design*root_weight[:,None],
                                                     y_pilot[ix]*root_weight[:,None], rcond=1e-10)
            pred[start+j] = coef[0]
            if rank < design.shape[1]:
                rank_loss += 1
            if singular[-1] > 0:
                cond.append(singular[0]/singular[-1])
    scaled = np.linalg.norm(pred-y_pilot.mean(axis=0), axis=1)/np.sqrt(np.sum(np.var(y_pilot, axis=0)))
    return pred, dict(k=k, query_count=len(x_query), rank_deficient=int(rank_loss),
                      neighborhood_radius_p50_p99=np.quantile(radius,[.5,.99]).tolist(),
                      prediction_norm_in_pilot_rms_q99_max=np.quantile(scaled,[.99,1.]).tolist(),
                      finite_condition_q99_max=np.quantile(cond,[.99,1.]).tolist() if cond else None)
