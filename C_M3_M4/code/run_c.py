# Run the fixed CoCo C presets. The only experiment inputs are the .npy files.
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')

import numpy as np
import scipy
import sklearn
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, adjusted_rand_score, f1_score,
                             normalized_mutual_info_score)
from threadpoolctl import threadpool_limits

from graph import CONFIG, build, filtered, ALPHA, THRESHOLD
from projection import initialize, project, em, output, K, EM_STEPS, VARIANCE

# Both views use the same preset within a dataset. No configuration search.
# Fields: name, filter family, depth, center columns, normalize rows.
PRESETS = {
    'cora': ('unit_source',  'source', 2, False, True),
    'amap': ('paper3',       'paper',  3, False, False),
    'eat':  ('center_unit3', 'paper',  3, True,  True),
    'uat':  ('unit_source',  'source', 3, False, True),
}
VIEWS = ('M3', 'M4')
SEEDS = (0, 1, 2, 3, 4)
METRICS = ('ACC', 'NMI', 'ARI', 'F1_macro')
KMEANS = dict(init='k-means++', n_init=20, max_iter=500, tol=1e-4, algorithm='lloyd')
WORKERS, THREADS = 2, 4


def preprocess(x, center, normalize):
    if center:
        x = x - x.mean(axis=0, keepdims=True)
    if normalize:
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return x


def evaluate(truth,pred,k):
    _,truth=np.unique(truth,return_inverse=True)
    if len(truth)!=len(pred) or len(np.unique(truth))!=k or len(np.unique(pred))!=k:
        raise ValueError('Unexpected number of clusters or samples')
    table=np.zeros((k,k),dtype=np.int64)
    np.add.at(table,(truth,pred),1)
    rr,cc=linear_sum_assignment(-table)
    perm=np.empty(k,dtype=np.int64)
    perm[cc]=rr
    aligned=perm[pred]
    values=[accuracy_score(truth,aligned),
            normalized_mutual_info_score(truth,pred,average_method='arithmetic'),
            adjusted_rand_score(truth,pred),f1_score(truth,aligned,average='macro')]
    return {m:100*float(s) for m,s in zip(METRICS,values)}

def cluster(features,params,act,bias,k,seed):
    w,b,cols=params
    z=project(features,w,b if bias else 0.,act,np)
    mu,g,r=em(z,cols,np)
    post_err=np.abs(g.sum(1)-1.).max()
    mass_err=np.max(np.abs(r.sum(1)-z.sum(1)))/max(1.,np.abs(z).sum(1).max())
    latent=output(z,r,np)
    if max(post_err,mass_err)>3e-5 or not np.isfinite(latent).all():
        raise ArithmeticError('Low-rank reconstruction check failed')
    with threadpool_limits(limits=1,user_api='blas'):
        km=KMeans(n_clusters=k,random_state=seed,**KMEANS).fit(latent)
    return km.labels_,dict(inertia=float(km.inertia_),iterations=int(km.n_iter_),
                           posterior_error=float(post_err),row_conservation_error=float(mass_err))


def save_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8-sig') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, info):
    with path.open('x', encoding='utf-8') as fp:
        json.dump(info, fp, indent=2, ensure_ascii=False)


def run_dataset(name, data, out):
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    _, f, k, width, _, act = CONFIG[name]
    key, family, depth, center, normalize = PRESETS[name]
    tic = time.perf_counter()
    rows = []
    with threadpool_limits(limits=THREADS):
        x, ops = build(data, name, {family})
        for seed in SEEDS:
            # Only Cora has a seed-dependent PCA step.
            if name == 'cora' or seed == SEEDS[0]:
                inputs = filtered(x, ops, name, seed, {(family, depth)})
            params = initialize(seed, 500 if name == 'cora' else f, width)
            for view in VIEWS:
                features = preprocess(inputs[family, depth, view], center, normalize)
                pred, checks = cluster(features, params, act, True, k, seed)
                # Read ground truth only after clustering, for scoring.
                y = np.load(data / name / (name + '_label.npy'), allow_pickle=False).reshape(-1)
                scores = evaluate(y, pred, k)
                if not all(math.isfinite(v) for v in scores.values()):
                    raise ArithmeticError('Non-finite score')
                rows.append(dict(dataset=name, variant=view, seed=seed, config=key,
                                 **scores, family=family, layers=depth, bias=1,
                                 kappa=ops[family][view][1], **checks))
            print(name, 'seed', seed, 'M3/M4 complete', flush=True)
    save_csv(out / 'supplement' / (name + '.csv'), rows)
    summaries = []
    for view in VIEWS:
        group = [r for r in rows if r['variant'] == view]
        if tuple(r['seed'] for r in group) != SEEDS:
            raise RuntimeError('Incomplete seed set')
        save_csv(out / 'results' / f'{name}_{view}.csv', group)
        summary = dict(dataset=name, variant=view, n_seeds=len(group), config=key)
        for metric in METRICS:
            values = [r[metric] for r in group]
            summary[metric + '_mean'] = statistics.mean(values)
            summary[metric + '_std'] = statistics.pstdev(values)
        summaries.append(summary)
    timing = dict(dataset=name, rows=len(rows), seconds=time.perf_counter()-tic)
    return summaries, timing


def main():
    p = argparse.ArgumentParser(description='CoCo C: fixed single-view M3 and M4, seeds 0-4.')
    p.add_argument('--data', type=Path, required=True, help='Directory with cora, amap, eat and uat')
    p.add_argument('--out', type=Path, help='A new output directory. Default: a timestamped directory')
    args = p.parse_args()
    data = args.data.expanduser().resolve()
    out = (args.out or Path(datetime.now().strftime('C_results_%Y%m%d_%H%M%S_%f'))).resolve()
    if out.exists():
        p.error(f'Output already exists. Choose a new --out directory: {out}')
    for name in PRESETS:
        for part in ('adj', 'feat', 'label'):
            src = data / name / f'{name}_{part}.npy'
            if not src.is_file():
                p.error(f'Missing data file: {src}')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'supplement').mkdir()
    (out / 'results').mkdir()
    info = dict(start=datetime.now().astimezone().isoformat(), python=sys.version,
                platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
                torch=torch.__version__, sklearn=sklearn.__version__, device='cpu',
                workers=WORKERS, threads=THREADS, seeds=SEEDS, kmeans=KMEANS,
                chosen={d: t[0] for d, t in PRESETS.items()},
                datasets={d: dict(family=t[1], layers=t[2], center=t[3], normalize=t[4],
                                  clusters=CONFIG[d][2], width=CONFIG[d][3], activation=CONFIG[d][5])
                          for d, t in PRESETS.items()},
                em_steps=EM_STEPS, rank=K, sigma=VARIANCE, alpha=ALPHA,
                ppr_threshold_paper=THRESHOLD, projection='fixed at initialization with bias',
                code_sha256={fn: hashlib.sha256(Path(__file__).with_name(fn).read_bytes()).hexdigest()
                             for fn in ('run_c.py', 'projection.py', 'graph.py')})
    save_json(out / 'supplement' / 'settings.json', info)
    # Use a fresh process for each dataset, keeping memory and thread limits local.
    with ProcessPoolExecutor(max_workers=WORKERS, max_tasks_per_child=1) as pool:
        tasks = {ds: pool.submit(run_dataset, ds, data, out) for ds in ('amap', 'cora', 'eat', 'uat')}
        results = [tasks[ds].result() for ds in PRESETS]
    save_csv(out / 'C_summary.csv', [row for batch, _ in results for row in batch])
    save_json(out / 'supplement' / 'complete.json', dict(finish=datetime.now().astimezone().isoformat(),
                                                    jobs=[job for _, job in results]))
    print('Completed 40 evaluations. Summary:', out / 'C_summary.csv')


if __name__ == '__main__':
    main()
