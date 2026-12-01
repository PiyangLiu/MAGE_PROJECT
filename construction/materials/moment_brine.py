"""Conditional dilute-solute moment quadrature using distinct native pressure knots."""
import argparse,hashlib
import numpy as np
from scipy.special import gammaln
from scipy.optimize import least_squares
from selector import ROOT,R,Library,fields,dump
from native_brine import MW,ingredients,native,pair
from native_exchange import examples
from brine_chart import inverse,values
from threadpoolctl import threadpool_limits

def knots(tau,levels,zero):
    n=np.arange(levels)
    rel=np.exp(n*np.log(np.maximum(n,1))-n-gammaln(n+1))
    count=np.maximum(1,np.rint(zero*rel).astype(int))
    expected=np.geomspace(1.6,400,100)/tau
    def residual(logs):
        q=np.r_[1e-8,np.exp(logs)]
        logits=q*(1+np.log(expected[:,None]/q))+np.log(count)
        w=np.exp(logits-logits.max(1)[:,None]);pred=w@q/w.sum(1)
        return np.log(pred/expected)
    sol=least_squares(residual,np.log(n[1:]),bounds=(np.log(n[1:]*.35),np.log(n[1:]*2)),max_nfev=80)
    return np.r_[1e-8,np.exp(sol.x)]*tau,count

def liquid(tau,levels,zero,nt,nm):
    qh,cnt=knots(tau,levels,zero)
    # The quadrature multiplicities are realized at distinct physical pressures.
    qt=[];P=[]
    for h,num in zip(qh,cnt):
        qt.extend([h]*num)
        P.extend(np.linspace(.3e6,49e6,num) if num>1 else [14e6])
    tv=np.linspace(286,432,nt);mv=np.linspace(.0001,np.sqrt(5.5),nm)**2
    t,m,ii=np.meshgrid(tv,mv,np.arange(len(P)),indexing='ij')
    t=t.ravel();m=m.ravel();ii=ii.ravel();p=np.array(P)[ii];h=np.array(qt)[ii]
    a,_,_,_,_,vh,_,_=ingredients(t,p,m)
    vol=a['vw']*(1-a['kw']*(p-1e5))/MW+m*1.7e-5
    return native(t,p,m,h*vol/(1-h*vh),np.full(len(h),.01),False)
def metrics(models,tau,gauge,l):
    x=l.q[:,1:]/l.q[:,1:].sum(1)[:,None];rs=[]
    for i in range(0,len(x),64):
        s=slice(i,i+64);p=l.phi[s];sr=x[s,2]/x[s,1]
        e=inverse(l.eta[s],models,tau,gauge,p,sr)
        f,_,v=values(e,models,tau,gauge,p,sr,False)
        rs.append(np.c_[v[0][2][:,0]-x[s,0],abs(f).max(1)])
    return np.concatenate(rs)
def main():
    threadpool_limits(1)
    out=ROOT/'generated_moments/brine';out.mkdir(parents=True,exist_ok=False)
    tt,pp,mm=np.meshgrid(np.linspace(288,430,18),np.geomspace(.75e6,53e6,20),[.001,2.5,5.5],indexing='ij')
    gas=pair(tt.ravel(),pp.ravel(),mm.ravel())[1];l,g=examples('brine',192,6831)
    hist=[];best=None
    for tl in (25.,50.,100.,160.,240.):
        for lv,zero,nt,nm in [(9,5,21,10),(8,10,16,8),(10,8,13,9),(9,4,21,12),(7,4,22,13)]:
            liq=liquid(tl,lv,zero,nt,nm)
            if len(liq.phi)+len(gas.phi)>5000:continue
            for tg in [5.,25.]:
                gauge=float(np.median(g.phi-fields(gas,g.eta,tg)[0]))
                r=metrics([liq,gas],[tl,tg],gauge,l);err=abs(r[:,0]);obj=err.mean()+.2*np.quantile(err,.97)
                key=(int(sum(r[:,1]>1e-7)),obj)
                entry=dict(config=[tl,tg,lv,zero,nt,nm],count=[len(liq.phi),len(gas.phi)],score=key,MAE=float(err.mean()),max=float(err.max()))
                hist.append(entry)
                if best is None or key<best:
                    best=key;print(entry,flush=True);archive=dict(shared_offset=gauge,tau=[tl,tg])
                    for k,m in enumerate([liq,gas]):
                        for field in ('eta','phi','q'):archive[field+str(k)]=getattr(m,field)
                    np.savez_compressed(out/'supports.npz',**archive)
                dump(out/'selection.json',dict(trace=hist,sha256=hashlib.sha256((out/'supports.npz').read_bytes()).hexdigest()))
if __name__=='__main__':main()
