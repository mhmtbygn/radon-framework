
EPS_LS=0.05
def prep(d, tr_mask=None):
    """Scale-adaptive anchoring: global train scaling, then each window is centred on its last value and divided by the SD of its last 24 h (floored at EPS_LS)."""
    tr=d['tr'] if tr_mask is None else tr_mask
    mu=np.nanmean(d['X'][tr]); sd=np.nanstd(d['X'][tr])
    Xn=((d['X']-mu)/sd).astype(np.float32); Yn=((d['Y']-mu)/sd).astype(np.float32)
    last=Xn[:,-1:]
    ls=np.maximum(Xn[:,-24:].std(1,keepdims=True),EPS_LS).astype(np.float32)
    Xf=np.concatenate([(Xn-last)/ls,last,np.log(ls),d['cal']],1).astype(np.float32)
    return Xf,((Yn-last)/ls).astype(np.float32),last,ls,mu,sd
def build(name, din, L=72):
    if name=='MLP': m=MLP(din,24)
    elif name=='LSTM': m=LSTMNet(ncal=6)
    elif name=='KAN': m=KAN(din,24,width=64,depth=2,grid=8)
    elif name=='SNN': m=SNNp(ncal=5)
    elif name=='HC': m=HyperNet(din,24,d=128,n=4,depth=4,block='ffn')
    elif name=='HC-KAN': m=HyperNet(din,24,d=64,n=4,depth=3,block='kan')
    if hasattr(m,'L'): m.L=L
    return m
def train_torch(name, d, seed=0, max_epochs=60, patience=8, lr=1e-3, bs=256, verbose=False, return_model=False):
    torch.manual_seed(seed); np.random.seed(seed)
    Xf,T,last,ls,mu,sd=prep(d); tr,va=d['tr'],d['va']
    Xt=torch.from_numpy(Xf[tr]); Tt=torch.from_numpy(T[tr]); Xv=torch.from_numpy(Xf[va]); Tv=torch.from_numpy(T[va])
    m=build(name,Xf.shape[1]); opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=0.5,patience=3)
    best=1e9; best_state=None; bad=0; hist=[]; t0=time.time()
    for ep in range(max_epochs):
        m.train(); perm=torch.randperm(len(Xt)); tl=0
        for i in range(0,len(Xt),bs):
            b=perm[i:i+bs]; opt.zero_grad(); loss=F.mse_loss(m(Xt[b]),Tt[b]); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),1.0); opt.step(); tl+=loss.item()*len(b)
        m.eval()
        with torch.no_grad(): vl=sum(F.mse_loss(m(Xv[i:i+2048]),Tv[i:i+2048],reduction='sum').item() for i in range(0,len(Xv),2048))/Tv.numel()
        sched.step(vl); hist.append((ep,tl/len(Xt),vl))
        if vl<best-1e-6: best=vl; best_state={k:v.clone() for k,v in m.state_dict().items()}; bad=0
        else:
            bad+=1
            if bad>=patience: break
    m.load_state_dict(best_state); m.eval()
    with torch.no_grad(): P=np.concatenate([m(torch.from_numpy(Xf[i:i+2048])).numpy() for i in range(0,len(Xf),2048)])
    pred=(last+ls*P)*sd+mu
    info=dict(epochs=len(hist), best_val_mse=best, train_s=time.time()-t0, params=sum(p.numel() for p in m.parameters()), hist=hist)
    return (pred, info, m) if return_model else (pred, info, None)
def fit_ridge(d):
    Xf,T,last,ls,mu,sd=prep(d); tr,va=d['tr'],d['va']; best=None
    for a in [0.1,1,10,100,1000]:
        r=Ridge(alpha=a).fit(Xf[tr],T[tr]); v=np.mean((r.predict(Xf[va])-T[va])**2)
        if best is None or v<best[0]: best=(v,a,r)
    return (last+ls*best[2].predict(Xf))*sd+mu, dict(alpha=best[1],best_val_mse=best[0])
