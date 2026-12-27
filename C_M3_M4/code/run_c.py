"""C only. Example: python -B code/run_c.py --device cuda --output fresh_results"""
from pathlib import Path
from datetime import datetime
from time import perf_counter
import sys, argparse, csv, json, math, platform
import numpy as np
import torch, scipy, sklearn
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (accuracy_score, f1_score, normalized_mutual_info_score,
                             adjusted_rand_score)
from threadpoolctl import threadpool_limits
from device import backend
from graph import load_graph, views, CONFIG, ALPHA, THRESHOLD, LAYERS
from projection import paired, initialize, K, EM_STEPS, VARIANCE, EPOCHS, ANCHOR_WEIGHT
from kmeans_gpu import kmeans

ROOT = Path(__file__).resolve().parent.parent
SEEDS = range(10)
METRICS = ["ACC","NMI","ARI","F1_macro"]
TRACE = ["objective","weighted_distance","anchor_error","relative_W_change",
         "row_conservation_error","posterior_error","smallest_component_mass",
         "node_variation","relative_mean_dispersion"]

@torch.no_grad()
def measure(yhat,labels,k,seed):
    # Identical K-means candidate indices across projections for this seed.
    if not np.isfinite(yhat).all():
        raise ArithmeticError("Invalid representation")
    np.random.seed(seed)
    labels_pred,centers = kmeans(torch.from_numpy(np.ascontiguousarray(yhat)),
                             k,device=torch.device("cpu"))
    pred=labels_pred.numpy().reshape(-1)
    if len(np.unique(pred))!=k or not torch.isfinite(centers).all():
        raise ArithmeticError("Invalid clusters")
    _,truth = np.unique(labels,return_inverse=True)
    table=np.zeros((k,k),dtype=np.int64)
    np.add.at(table,(truth,pred),1)
    rr,cc=linear_sum_assignment(-table)
    assignment=np.empty(k,dtype=np.int64)
    assignment[cc]=rr
    matched=assignment[pred]
    scores=[accuracy_score(truth,matched),
            normalized_mutual_info_score(truth,pred,average_method="arithmetic"),
            adjusted_rand_score(truth,pred),f1_score(truth,matched,average="macro")]
    return [100*float(v) for v in scores]

def run(args):
    data=args.data.resolve()
    out=args.output.resolve()
    if out.exists():
        raise FileExistsError("Use an unused --output to protect all existing measurements")
    for name in CONFIG:
        for part in ('adj','feat','label'):
            if not (data/name/(name+'_'+part+'.npy')).is_file():raise FileNotFoundError(name+'_'+part)
    xp=backend(args.device)
    info={"start":datetime.now().astimezone().isoformat(),"data":str(data),
          "platform":platform.platform(),"python":sys.version,"numpy":np.__version__,
          "torch":torch.__version__,"scikit-learn":sklearn.__version__,"scipy":scipy.__version__,
          "device":args.device,"threads":6,"seeds":list(SEEDS),"config":CONFIG,"alpha":ALPHA,
          "threshold":THRESHOLD,"filter_steps":LAYERS,"K":K,"EM_steps":EM_STEPS,
          "sigma":VARIANCE,"proxy_epochs":EPOCHS,"anchor_weight":ANCHOR_WEIGHT,
          "rates":"from source setup.py","selection":"fixed step 0 vs proxy final only",
          "filters":{}}
    if xp is not np:
        gpu=xp.cuda.runtime.getDeviceProperties(0)['name']
        info.update(cupy=xp.__version__,gpu=str(gpu),runtime=xp.cuda.runtime.runtimeGetVersion())
    out.mkdir(parents=True,exist_ok=False)
    def report():
        (out/'settings.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    report()
    start=perf_counter()
    with (out/'runs.csv').open('x',newline='',encoding='utf-8-sig') as results, \
         (out/'training.csv').open('x',newline='',encoding='utf-8-sig') as trace:
        wr,log=csv.writer(results),csv.writer(trace)
        wr.writerow(['dataset','variant','seed','mode','epoch',*METRICS])
        log.writerow(['dataset','variant','seed','epoch',*TRACE])
        for name,(n,f,k,d,lr,act) in CONFIG.items():
            x,labels,ops=load_graph(data,name)
            info['filters'][name]={v:dict(kappa=kap,nnz=int(op.nnz)) for v,(op,kap) in ops.items()}
            report()
            print('Graph',name,info['filters'][name],flush=True)
            for seed in SEEDS:
                if seed==0 or name=='cora':
                    inputs=views(x,ops,name,seed)
                params=initialize(seed,inputs['M3'].shape[1],d)
                for variant in ('M3','M4'):
                    def checkpoint(step,stats):
                        log.writerow([name,variant,seed,step,*stats])
                        trace.flush()
                    # No labels available to the optimizer. Score both endpoints only after training.
                    endpoints=list(paired(inputs[variant],params,act,lr,xp,checkpoint))
                    for mode,latent,stats in endpoints:
                        epoch=0 if mode=='fixed' else EPOCHS
                        metrics=measure(latent,labels,k,seed)
                        if not all(map(math.isfinite,metrics)): raise ArithmeticError('Score failure')
                        wr.writerow([name,variant,seed,mode,epoch,*metrics])
                        results.flush()
                        print(f'{perf_counter()-start:7.1f}s',name,variant,seed,mode,
                              *(f'{x:.3f}' for x in metrics),'dW',round(stats[3],6),flush=True)
                    del endpoints,latent
            del x,ops,inputs,params
            if xp is not np:xp.get_default_memory_pool().free_all_blocks()
    info['finish']=datetime.now().astimezone().isoformat()
    info['seconds']=perf_counter()-start
    report()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--data',type=Path,default=ROOT.parent/'CoCo-C'/'CoCo-main'/'dataset')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=6):run(p.parse_args())
