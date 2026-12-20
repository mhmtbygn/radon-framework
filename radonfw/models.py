"""Forecaster architectures: Kolmogorov-Arnold, spiking (PLIF), hyper-connection, MLP and LSTM."""
import torch, torch.nn as nn, torch.nn.functional as F, math

# ---------- Kolmogorov-Arnold layer (B-spline, efficient-KAN formulation) ----------
class KANLinear(nn.Module):
    def __init__(self, din, dout, grid=8, k=3, lo=-3.0, hi=3.0):
        super().__init__()
        self.din, self.dout, self.G, self.k = din, dout, grid, k
        h=(hi-lo)/grid
        g=torch.arange(-k, grid+k+1, dtype=torch.float32)*h+lo
        self.register_buffer('grid', g.expand(din,-1).contiguous())
        self.base=nn.Linear(din,dout)
        self.spline_w=nn.Parameter(torch.randn(dout,din,grid+k)*0.1/math.sqrt(din))
        self.spline_s=nn.Parameter(torch.ones(dout,din))
    def bspline(self, x):
        g=self.grid; x=x.unsqueeze(-1)
        B=((x>=g[:,:-1])&(x<g[:,1:])).to(x.dtype)
        for p in range(1,self.k+1):
            B=(x-g[:,:-(p+1)])/(g[:,p:-1]-g[:,:-(p+1)])*B[...,:-1] + (g[:,p+1:]-x)/(g[:,p+1:]-g[:,1:(-p)])*B[...,1:]
        return B  # (N,din,G+k)
    def forward(self,x):
        y=self.base(F.silu(x))
        Bx=self.bspline(x).reshape(x.shape[0],-1)
        W=(self.spline_w*self.spline_s.unsqueeze(-1)).reshape(self.dout,-1)
        return y+Bx@W.t()

class KAN(nn.Module):
    def __init__(self, din, dout, width=64, depth=2, grid=8):
        super().__init__()
        dims=[din]+[width]*(depth-1)+[dout]
        self.layers=nn.ModuleList([KANLinear(a,b,grid=grid) for a,b in zip(dims[:-1],dims[1:])])
        self.norms=nn.ModuleList([nn.LayerNorm(b) for b in dims[1:-1]])
    def forward(self,x):
        for i,l in enumerate(self.layers):
            x=l(x)
            if i<len(self.norms): x=self.norms[i](x)
        return x

# ---------- Spiking network: recurrent parametric LIF with surrogate gradient ----------
class SpikeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v); return (v>0).to(v.dtype)
    @staticmethod
    def backward(ctx, g):
        v,=ctx.saved_tensors
        return g/(1+10*v.abs())**2   # fast-sigmoid surrogate, slope 10
spike=SpikeFn.apply
class PLIFLayer(nn.Module):
    def __init__(self, din, dh, recurrent=True):
        super().__init__()
        self.fc=nn.Linear(din,dh); self.rec=nn.Linear(dh,dh,bias=False) if recurrent else None
        self.beta_raw=nn.Parameter(torch.full((dh,),2.0))   # membrane decay = sigmoid(beta_raw)
        self.th=1.0
    def forward(self, xseq):  # (N,T,din)
        N,T,_=xseq.shape; dh=self.fc.out_features
        u=xseq.new_zeros(N,dh); s=xseq.new_zeros(N,dh); beta=torch.sigmoid(self.beta_raw)
        I=self.fc(xseq); out=[]
        for t in range(T):
            cur=I[:,t]+(self.rec(s) if self.rec is not None else 0)
            u=beta*u+(1-beta)*cur - s*self.th      # soft reset by subtraction
            s=spike(u-self.th); out.append(s)
        return torch.stack(out,1)
class SNN(nn.Module):
    """Input window fed step-by-step (direct current encoding of value and its first difference);
    two recurrent PLIF layers; readout = leaky non-spiking integrator of spikes, then linear to 24 outputs."""
    def __init__(self, ncal=4, dh=128, dout=24):
        super().__init__()
        self.enc=nn.Linear(2,32)
        self.l1=PLIFLayer(32,dh); self.l2=PLIFLayer(dh,dh)
        self.ro_beta=nn.Parameter(torch.tensor(2.0))
        self.head=nn.Sequential(nn.Linear(dh+ncal+1,128),nn.SiLU(),nn.Linear(128,dout))
        self.L=None
    def forward(self, x):  # x: (N, L+ncal) ; first L are the window
        w=x[:,:self.L]; cal=x[:,self.L:]
        dw=torch.cat([torch.zeros_like(w[:,:1]),w[:,1:]-w[:,:-1]],1)
        seq=self.enc(torch.stack([w,dw],-1))
        s2=self.l2(self.l1(seq))
        b=torch.sigmoid(self.ro_beta); m=torch.zeros_like(s2[:,0])
        for t in range(s2.shape[1]): m=b*m+(1-b)*s2[:,t]
        return self.head(torch.cat([m,cal,w[:,-1:]],1))

# ---------- Hyper-connections (Zhu et al., ICLR 2025): dynamic HC on a residual stream ----------
class HCBlock(nn.Module):
    """n parallel residual streams H (N,n,d). Width connection mixes streams into the block input,
    depth connection writes the block output back with learned beta; streams are remixed by A_r.
    Dynamic variant: alpha/beta offsets predicted from the normalized streams (tanh-scaled)."""
    def __init__(self, d, n, idx, fn):
        super().__init__()
        self.n=n; self.fn=fn; self.norm=nn.LayerNorm(d)
        Am=torch.zeros(n,1); Am[idx%n,0]=1.0
        self.static_alpha=nn.Parameter(torch.cat([Am,torch.eye(n)],1))   # (n, 1+n)
        self.static_beta=nn.Parameter(torch.ones(n))
        self.dyn_alpha=nn.Parameter(torch.zeros(d,n+1)); self.dyn_beta=nn.Parameter(torch.zeros(d))
        self.s_a=nn.Parameter(torch.tensor(0.01)); self.s_b=nn.Parameter(torch.tensor(0.01))
    def forward(self,Hs):
        Hn=self.norm(Hs)
        alpha=self.static_alpha+self.s_a*torch.tanh(Hn@self.dyn_alpha)   # (N,n,1+n)
        beta=self.static_beta+self.s_b*torch.tanh(Hn@self.dyn_beta)      # (N,n)
        mix=alpha.transpose(1,2)@Hs        # (N,1+n,d)
        h_in=mix[:,0]; H_res=mix[:,1:]
        h_out=self.fn(h_in)
        return H_res+beta.unsqueeze(-1)*h_out.unsqueeze(1)
class FFN(nn.Module):
    def __init__(self,d,mult=2,drop=0.1):
        super().__init__(); self.net=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*mult),nn.SiLU(),nn.Dropout(drop),nn.Linear(d*mult,d))
    def forward(self,x): return self.net(x)
class KANFn(nn.Module):
    def __init__(self,d,grid=6):
        super().__init__(); self.norm=nn.LayerNorm(d); self.k=KANLinear(d,d,grid=grid)
    def forward(self,x): return self.k(self.norm(x))
class HyperNet(nn.Module):
    def __init__(self, din, dout, d=128, n=4, depth=4, block='ffn'):
        super().__init__()
        self.n=n; self.inp=nn.Linear(din,d)
        mk=(lambda: FFN(d)) if block=='ffn' else (lambda: KANFn(d))
        self.blocks=nn.ModuleList([HCBlock(d,n,i,mk()) for i in range(depth)])
        self.out=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,dout))
    def forward(self,x):
        h=self.inp(x); Hs=h.unsqueeze(1).repeat(1,self.n,1)
        for b in self.blocks: Hs=b(Hs)
        return self.out(Hs.sum(1))

# ---------- baselines ----------
class MLP(nn.Module):
    def __init__(self,din,dout,d=256):
        super().__init__(); self.net=nn.Sequential(nn.Linear(din,d),nn.SiLU(),nn.Dropout(0.1),nn.Linear(d,d),nn.SiLU(),nn.Linear(d,dout))
    def forward(self,x): return self.net(x)
class LSTMNet(nn.Module):
    def __init__(self,ncal=4,dh=64,dout=24):
        super().__init__(); self.lstm=nn.LSTM(1,dh,batch_first=True); self.head=nn.Linear(dh+ncal,dout); self.L=None
    def forward(self,x):
        w=x[:,:self.L].unsqueeze(-1); cal=x[:,self.L:]
        o,_=self.lstm(w); return self.head(torch.cat([o[:,-1],cal],1))

class SNNp(SNN):
    """Patch-encoded spiking variant: the 72-h window is split into 24 patches of 3 h (value + first difference per hour)."""
    def __init__(self, ncal=4, dh=96, dout=24, patch=3):
        super().__init__(ncal=ncal,dh=dh,dout=dout); self.patch=patch; self.enc=nn.Linear(2*patch,32)
    def forward(self,x):
        w=x[:,:self.L]; cal=x[:,self.L:]
        dw=torch.cat([torch.zeros_like(w[:,:1]),w[:,1:]-w[:,:-1]],1)
        N=w.shape[0]; T=self.L//self.patch
        seq=self.enc(torch.cat([w.reshape(N,T,self.patch),dw.reshape(N,T,self.patch)],-1))
        s2=self.l2(self.l1(seq))
        b=torch.sigmoid(self.ro_beta); m=torch.zeros_like(s2[:,0])
        for t in range(T): m=b*m+(1-b)*s2[:,t]
        return self.head(torch.cat([m,cal,w[:,-1:]],1))

# ---------- variants used by the scale-adaptive representation ----------
# The scale-adaptive input is [relative lags (L), level, log scale, calendar (4)].
class SNNp_SA(SNNp):
    """Patch-encoded spiking forecaster reading the relative lags; level, log scale and calendar go to the head."""
    def forward(self, x):
        w = x[:, :self.L]; lev = x[:, self.L:self.L + 1]; cal = x[:, self.L + 1:]
        dw = torch.cat([torch.zeros_like(w[:, :1]), w[:, 1:] - w[:, :-1]], 1)
        N = w.shape[0]; T = self.L // self.patch
        seq = self.enc(torch.cat([w.reshape(N, T, self.patch), dw.reshape(N, T, self.patch)], -1))
        s2 = self.l2(self.l1(seq))
        b = torch.sigmoid(self.ro_beta); m = torch.zeros_like(s2[:, 0])
        for t in range(T): m = b * m + (1 - b) * s2[:, t]
        return self.head(torch.cat([m, cal, lev], 1))

    def spikes(self, x):
        """Spike trains of both layers (for firing-rate probes)."""
        w = x[:, :self.L]; dw = torch.cat([torch.zeros_like(w[:, :1]), w[:, 1:] - w[:, :-1]], 1)
        N = w.shape[0]; T = self.L // self.patch
        seq = self.enc(torch.cat([w.reshape(N, T, self.patch), dw.reshape(N, T, self.patch)], -1))
        s1 = self.l1(seq); return s1, self.l2(s1)


class LSTMNet_SA(LSTMNet):
    def __init__(self, ncal=6, dh=64, dout=24):
        nn.Module.__init__(self); self.lstm = nn.LSTM(1, dh, batch_first=True); self.head = nn.Linear(dh + ncal, dout); self.L = None


def build(name, din, L=72, n_extra=6):
    """Forecasters of the framework. n_extra = number of non-lag inputs (level, log scale, 4 calendar terms)."""
    if name == 'MLP': m = MLP(din, 24)
    elif name == 'LSTM': m = LSTMNet_SA(ncal=n_extra)
    elif name == 'KAN': m = KAN(din, 24, width=64, depth=2, grid=8)
    elif name == 'SNN': m = SNNp_SA(ncal=n_extra - 1)
    elif name == 'HC': m = HyperNet(din, 24, d=128, n=4, depth=4, block='ffn')
    elif name == 'HC-KAN': m = HyperNet(din, 24, d=64, n=4, depth=3, block='kan')
    else: raise ValueError(name)
    if hasattr(m, 'L'): m.L = L
    return m


def zero_output_layer(m):
    """Set the last linear layer to zero so that the initial forecast equals persistence (optional; off in the reported runs)."""
    last = [mod for mod in m.modules() if isinstance(mod, nn.Linear)][-1]
    with torch.no_grad():
        last.weight.zero_(); last.bias.zero_()
    return m
