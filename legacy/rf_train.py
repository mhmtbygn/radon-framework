
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
def prep(d):
    tr=d['tr']; mu=np.nanmean(d['X'][tr]); sd=np.nanstd(d['X'][tr])
    Xn=((d['X']-mu)/sd).astype(np.float32); Yn=((d['Y']-mu)/sd).astype(np.float32)
    last=Xn[:,-1:]
    Xf=np.concatenate([Xn,d['cal']],1).astype(np.float32)
    return Xf, Yn-last, last, mu, sd
def build(name, din, L=72):
    if name=='MLP': m=MLP(din,24)
    elif name=='LSTM': m=LSTMNet()
    elif name=='KAN': m=KAN(din,24,width=64,depth=2,grid=8)
    elif name=='SNN': m=SNNp()
    elif name=='HC': m=HyperNet(din,24,d=128,n=4,depth=4,block='ffn')
    elif name=='HC-KAN': m=HyperNet(din,24,d=64,n=4,depth=3,block='kan')
    if hasattr(m,'L'): m.L=L
    return m
def train_torch(name, d, seed=0, max_epochs=60, patience=8, lr=1e-3, bs=256, verbose=False):
    torch.manual_seed(seed); np.random.seed(seed)
    Xf,T,last,mu,sd=prep(d)
    tr,va=d['tr'],d['va']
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
        with torch.no_grad(): vl=float(np.mean([F.mse_loss(m(Xv[i:i+2048]),Tv[i:i+2048]).item()*len(Xv[i:i+2048]) for i in range(0,len(Xv),2048)])*0+sum(F.mse_loss(m(Xv[i:i+2048]),Tv[i:i+2048],reduction='sum').item() for i in range(0,len(Xv),2048))/Tv.numel())
        sched.step(vl); hist.append((ep,tl/len(Xt),vl))
        if verbose: print(name,ep,round(tl/len(Xt),5),round(vl,5))
        if vl<best-1e-6: best=vl; best_state={k:v.clone() for k,v in m.state_dict().items()}; bad=0
        else:
            bad+=1
            if bad>=patience: break
    m.load_state_dict(best_state); m.eval()
    with torch.no_grad():
        P=np.concatenate([m(torch.from_numpy(Xf[i:i+2048])).numpy() for i in range(0,len(Xf),2048)])
    pred=(P+last)*sd+mu
    return pred, dict(epochs=len(hist), best_val_mse=best, train_s=time.time()-t0, params=sum(p.numel() for p in m.parameters()), hist=hist), m
def fit_ridge(d):
    Xf,T,last,mu,sd=prep(d); tr,va=d['tr'],d['va']
    best=None
    for a in [0.1,1,10,100,1000]:
        r=Ridge(alpha=a).fit(Xf[tr],T[tr]); v=np.mean((r.predict(Xf[va])-T[va])**2)
        if best is None or v<best[0]: best=(v,a,r)
    P=best[2].predict(Xf); return (P+last)*sd+mu, dict(alpha=best[1],best_val_mse=best[0])
def persistence(d): return np.repeat(d['X'][:,-1:],24,1)
def scores(Y,P,mask):
    y=Y[mask]; p=P[mask]
    out={}
    for h in [1,3,6,12,24]: out[f'R2_h{h}']=r2_score(y[:,h-1],p[:,h-1])
    out['R2_mean']=float(np.mean([r2_score(y[:,j],p[:,j]) for j in range(24)]))
    out['R2_pooled']=r2_score(y.ravel(),p.ravel())
    out['RMSE']=float(np.sqrt(np.mean((y-p)**2))); out['MAE']=float(np.mean(np.abs(y-p)))
    out['RMSE_h24']=float(np.sqrt(np.mean((y[:,23]-p[:,23])**2)))
    return out

def prep(d, tr_mask=None):
    tr=d['tr'] if tr_mask is None else tr_mask
    mu=np.nanmean(d['X'][tr]); sd=np.nanstd(d['X'][tr])
    Xn=((d['X']-mu)/sd).astype(np.float32); Yn=((d['Y']-mu)/sd).astype(np.float32)
    last=Xn[:,-1:]
    Xrel=Xn-last                       # level-free window (relative to the forecast origin)
    Xf=np.concatenate([Xrel,last,d['cal']],1).astype(np.float32)   # L + 1 + 4 features
    return Xf, Yn-last, last, mu, sd

def _snn_forward(self,x):
    w=x[:,:self.L]; lev=x[:,self.L:self.L+1]; cal=x[:,self.L+1:]
    dw=torch.cat([torch.zeros_like(w[:,:1]),w[:,1:]-w[:,:-1]],1)
    N=w.shape[0]; T=self.L//self.patch
    seq=self.enc(torch.cat([w.reshape(N,T,self.patch),dw.reshape(N,T,self.patch)],-1))
    s2=self.l2(self.l1(seq))
    b=torch.sigmoid(self.ro_beta); m=torch.zeros_like(s2[:,0])
    for t in range(T): m=b*m+(1-b)*s2[:,t]
    return self.head(torch.cat([m,cal,lev],1))
SNNp.forward=_snn_forward
def _lstm_init(self,ncal=5,dh=64,dout=24):
    nn.Module.__init__(self); self.lstm=nn.LSTM(1,dh,batch_first=True); self.head=nn.Linear(dh+ncal,dout); self.L=None
LSTMNet.__init__=_lstm_init
