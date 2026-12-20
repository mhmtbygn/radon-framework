
import os, sys, json, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
CACHE=os.environ['CS_WORKDIR']+'/.cache'
for f in ['rf_data.py','rf_models.py','rf_train.py','rf_train_local.py']: exec(open(CACHE+'/'+f).read())
torch.set_num_threads(1)
H=pd.read_csv(CACHE+'/radon_hourly_clean.csv',index_col=0,parse_dates=True)
STATIONS=['Gezin','Kosebayir','Sivrice','Sogukpinar']
NEURAL=['MLP','LSTM','SNN','KAN','HC','HC-KAN']
OUT=CACHE+'/exp'; os.makedirs(OUT,exist_ok=True)
rows=[]
PART=os.environ.get('RF_PART','all')
def log(r):
    rows.append(r); pd.DataFrame(rows).to_csv(OUT+f'/scores_long_{PART}.csv',index=False)
def run_set(tag, s, d, seeds):
    Y=d['Y']; te=d['te']
    preds={'Persistence':persistence(d)}
    pr,inf=fit_ridge(d); preds['Ridge']=pr
    for nm in NEURAL:
        P=[]
        for sd_ in seeds:
            p,inf,_=train_torch(nm,d,seed=sd_,max_epochs=60,patience=10 if nm=='SNN' else 8)
            P.append(p)
            sc=scores(Y,p,te); scv=scores(Y,p,d['va'])
            log(dict(protocol=tag,station=s,model=nm,seed=sd_,kind='single',epochs=inf['epochs'],train_s=round(inf['train_s'],1),params=inf['params'],
                     val_R2_mean=scv['R2_mean'],**sc))
            print(tag,s,nm,sd_,round(sc['R2_mean'],4),inf['epochs'],round(inf['train_s']),flush=True)
        preds[nm]=np.mean(P,0)
    for nm,p in preds.items():
        sc=scores(Y,p,te); scv=scores(Y,p,d['va'])
        log(dict(protocol=tag,station=s,model=nm,seed=-1,kind='ensemble' if nm in NEURAL else 'deterministic',val_R2_mean=scv['R2_mean'],**sc))
    np.savez_compressed(f'{OUT}/pred_{tag}_{s}.npz', Y=Y[te], t=d['times'][te].values.astype('datetime64[ns]').astype(np.int64),
                        **{k.replace('-','_'):v[te] for k,v in preds.items()})
# ---- Protocol B: purged blocked 5-fold CV over the whole record (1 seed)
K=5
for s in STATIONS:
    base=split_station(H[s]); n=len(base['t']); tt=base['times']; purge=pd.Timedelta(hours=L+HZ)
    edges=np.linspace(0,n,K+1).astype(int)
    for k in range(K):
        te=np.zeros(n,bool); te[edges[k]:edges[k+1]]=True
        t0,t1=tt[edges[k]], tt[edges[k+1]-1]
        trall=(~te)&((tt<t0-purge)|(tt>t1+purge))
        idx=np.where(trall)[0]; cut=idx[int(0.85*len(idx))]
        va=trall&(tt>=tt[cut]); tr=trall&(tt<tt[cut]-purge)
        d=dict(base); d.update(tr=tr,va=va,te=te)
        run_set(f'cv{k}',s,d,seeds=[0])
print('DONE',flush=True)
