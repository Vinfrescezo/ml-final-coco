"""Validate 80 pairs and 960 trace checkpoints, then summarize without selection."""
import sys, csv, statistics as st, itertools as it, json, math
from pathlib import Path

DATA = ['cora','amap','eat','uat']
VARIANTS = ['M3','M4']
METRICS = ['ACC','NMI','ARI','F1_macro']
MODES = ['fixed','trained_proxy']
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def require(ok,msg):
    if not ok:raise ValueError(msg)

def summarize(out):
    settings=json.loads((out/'settings.json').read_text(encoding='utf-8'))
    require('finish' in settings and settings['proxy_epochs']==1000 and
            settings['seeds']==list(range(10)) and settings['filter_steps']==3,'incomplete run')
    runs=read(out/'runs.csv')
    trace=read(out/'training.csv')
    ref=read(Path(__file__).with_name('figure2.csv'))
    paper={(r['dataset'],r['variant']):r for r in ref}
    require(len(ref)==8 and set(paper)==set(it.product(DATA,VARIANTS)),'figure 2 reference')
    samples={}
    for row in runs:
        key=(row['dataset'],row['variant'],int(row['seed']),row['mode'])
        require(key not in samples and int(row['epoch'])==(1000 if key[-1]==MODES[1] else 0),'duplicate/step')
        samples[key]={m:float(row[m]) for m in METRICS}
        require(all(math.isfinite(x) for x in samples[key].values()),'nonfinite metric')
    require(set(samples)==set(it.product(DATA,VARIANTS,range(10),MODES)),'missing score')
    control={}
    for row in trace:
        key=(row['dataset'],row['variant'],int(row['seed']),int(row['epoch']))
        require(key not in control,'duplicate checkpoint')
        values={k:float(v) for k,v in row.items() if k not in ('dataset','variant','seed','epoch')}
        require(all(math.isfinite(x) for x in values.values()),'nonfinite trace')
        require((values['relative_W_change']>0)==(key[-1]>0),'weight change')
        require(max(values['row_conservation_error'],values['posterior_error'])<=3e-5,'EM failed')
        control[key]=values
    require(set(control)==set(it.product(DATA,VARIANTS,range(10),[0,1,*range(100,1001,100)])),'trace')
    summary=[]; compare=[]
    for n in [10,5]:
        for ds,v in it.product(DATA,VARIANTS):
            rows=[]
            for mode in MODES:
                rows.append(dict(dataset=ds,variant=v,n_seeds=n,mode=mode))
            for m in METRICS:
                x,y=([samples[ds,v,s,mode][m] for s in range(n)] for mode in MODES)
                target=float(paper[ds,v][m])
                for row,a in zip(rows,[x,y]):
                    row[m+'_mean']=st.mean(a)
                    row[m+'_std']=st.pstdev(a)
                if n==10:
                    diff=[b-a for a,b in zip(x,y)]
                    compare.append(dict(dataset=ds,variant=v,metric=m,figure2_estimate=target,
                        fixed_mean=st.mean(x),fixed_std=st.pstdev(x),fixed_minus_figure=st.mean(x)-target,
                        trained_mean=st.mean(y),trained_std=st.pstdev(y),trained_minus_figure=st.mean(y)-target,
                        trained_minus_fixed=st.mean(diff),pair_difference_std=st.pstdev(diff),
                        n_trained_higher=sum(z>0 for z in diff),n_equal=sum(z==0 for z in diff),
                        n_trained_lower=sum(z<0 for z in diff)))
            summary.extend(rows)
    for file,values in [('summary.csv',summary),('comparison.csv',compare)]:
        with (out/file).open('x',encoding='utf-8-sig',newline='') as fp:
            wr=csv.DictWriter(fp,fieldnames=list(values[0]))
            wr.writeheader()
            wr.writerows(values)
    print('Verified 80 matched pairs, 160 evaluations and 960 checkpoints.')
    for r in compare:
        if r['metric']=='ACC':
            print(r['dataset'],r['variant'],'ACC paper, fixed, trained, difference, wins:',
                  *(round(r[k],4) for k in ['figure2_estimate','fixed_mean','trained_mean',
                        'trained_minus_fixed','n_trained_higher']))
    final=[v for k,v in control.items() if k[-1]==1000]
    print('min W relative change at final:',min(r['relative_W_change'] for r in final))
    print('max conservation error:',max(r['row_conservation_error'] for r in control.values()))
    print('near identical component means (<1e-6) at final:',
          sum(r['relative_mean_dispersion']<1e-6 for r in final))
    print('min component mass:',min(r['smallest_component_mass'] for r in control.values()))
    for key in ('fixed_minus_figure','trained_minus_figure'):
        print(key, 'MAE', st.mean(abs(r[key]) for r in compare))
if __name__=='__main__':
    summarize(Path(sys.argv[1]))
