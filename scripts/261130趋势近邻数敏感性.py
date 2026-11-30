"""Vary the trend neighbourhood on the nine archived training sets, keeping shell rules fixed."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.spatial import cKDTree

from playground.legacy.scripts.narrowband_sr.frozen_agreement import PREVIOUS, verify_frozen_rule
from playground.legacy.revisit._trend_gate import gated_local_trend
from playground.legacy.revisit._nugget import gather_shells, fit_shells

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results/scripts'
OLD = RESULTS / '261129多方案符号回归/261129-204229-955559-comparison'
NEW = RESULTS / '261129冻结一致性预测与符号回归/261129-223216-725004-prospective'
FACTORS = (.5, .75, 1., 1.5, 2.)
BLOCK = 256


def local_fit(x, y, query, factor):
    """Batched SVD of the same weighted least-squares problem as _local_linear.py."""
    k = min(len(x), max(x.shape[1]+1, int(np.ceil(factor*np.sqrt(len(x))))))
    tree = cKDTree(x)
    pred = np.empty((len(query), y.shape[1]))
    support = np.empty(len(query), dtype=bool)
    for start in range(0, len(query), 256):
        sl = slice(start, start+256)
        distance, ids = tree.query(query[sl], k=k)
        radius = distance[:, -1:]
        support[sl] = distance[:, 0] <= radius[:, 0]/2
        scale = np.where(radius > 0, radius, 1.)
        delta = (x[ids]-query[sl,None,:])/scale[:,:,None]
        design = np.concatenate((np.ones_like(delta[:,:,:1]), delta), axis=2)
        root_weight = np.exp(-(distance/scale)**2)
        inverse = np.linalg.pinv(design*root_weight[:,:,None], rcond=1e-10)
        pred[sl] = np.einsum('bk,bkj->bj', inverse[:,0,:]*root_weight, y[ids])
    return pred, support


def trend(x, y, query, factor):
    def fit(xp, yp, xq):
        return local_fit(xp, yp, xq, factor)

    # Only the global cross-validation weight is used by the four-period rule.
    gate = gated_local_trend(x, y, query, local_fit=fit)
    center = y.mean(axis=0)
    cuts = np.linspace(0, len(x), 5, dtype=int)
    fields, support = [], []
    for b in range(4):
        sl = slice(cuts[b] + (BLOCK//2 if b else 0), cuts[b+1] - (BLOCK//2 if b<3 else 0))
        field, active = fit(x[sl], y[sl], query)
        fields.append((field-center)*active[:,None])
        support.append(active)
    count = np.sum(support, axis=0)
    energy = np.einsum('bnd,bnd->n', fields, fields)
    total = np.sum(fields, axis=0)
    cross = np.einsum('nd,nd->n', total, total)-energy
    ratio = np.divide(cross, (count-1)*energy, out=np.zeros_like(energy), where=(count>=3)&(energy>0))
    weight = gate['global_weight']*np.clip(ratio, 0., 1.)
    return center + weight[:,None]*(gate['raw_prediction']-center)


def assess(job):
    folder, factor = job
    with np.load(folder/'development.npz') as data:
        x, y = data['x_train'], data['y_train']
    assert x.shape == y.shape == (16256,2)
    halves = (slice(0,8000),slice(8256,16256))
    intercepts = []
    for pilot, held in (halves, halves[::-1]):
        correction = trend(x[pilot], y[pilot], x[held], factor)
        cache = gather_shells(x[held], y[held]-correction, block=BLOCK, n_anchors=256)
        fitted = fit_shells(cache)
        intercepts.extend(fitted['intercept'][fitted['support']])
    r2 = 1-np.mean(intercepts)/np.var(y, axis=0).sum()
    if factor == 1.:
        if folder.parent == OLD:
            expected = json.loads((PREVIOUS/folder.name/'estimates.json').read_text())['arms']['agreement']['r2']
        else:
            expected = json.loads((folder/'preassessment.json').read_text())['r2']
        np.testing.assert_allclose(r2, expected, rtol=0, atol=1e-9)
    return dict(case=folder.name, factor=factor, r2=float(r2), supported=len(intercepts))


def main():
    verify_frozen_rule()
    folders = [p.parent for root in (OLD, NEW) for p in sorted(root.glob('*/development.npz'))]
    assert len(folders)==9
    now = datetime.now(ZoneInfo('Asia/Shanghai'))
    run = RESULTS / Path(__file__).stem / now.strftime('%y%m%d-%H%M%S-sweep')
    run.mkdir(parents=True)
    jobs = [(p,c) for p in folders for c in FACTORS]
    with (run/'run.log').open('w') as log, ProcessPoolExecutor(6) as pool:
        rows = []
        for row in pool.map(assess,jobs):
            rows.append(row)
            log.write(json.dumps(row)+'\n'); log.flush()
    for folder in folders:
        assert len({r['supported'] for r in rows if r['case']==folder.name})==1
    (run/'results.json').write_text(json.dumps(dict(factors=FACTORS, sources=[str(p.relative_to(ROOT)) for p in folders], rows=rows), indent=2)+'\n')
    print(run)


if __name__=='__main__':
    main()
