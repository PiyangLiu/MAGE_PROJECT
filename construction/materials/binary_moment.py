"""Resolve the 1-D binodal without creating local spikes in near-tangent density."""
import hashlib
import numpy as np
from scipy.interpolate import PchipInterpolator
from threadpoolctl import threadpool_limits
from cases import ROOT,R,joined
from native_pr import ties
from selector import Library,fields,dump
from validate import endpoints,load_model

def main():
    threadpool_limits(1);out=ROOT/'generated/binary';out.mkdir(parents=True,exist_ok=False)
    old,_=load_model(ROOT/'binary_seed/binary')
    rng=np.random.default_rng(884713)
    T=np.full(1200,300.);P=rng.uniform(.55e6,4.95e6,len(T))
    l,g=ties(T,P,False);expected=np.column_stack([m.q[:,1]/m.q[:,1:].sum(1) for m in (l,g)])
    hist=[];best=np.inf
    for count in [1250,1800]:
        grid=np.geomspace(.48e6,5.5e6,count)
        native=ties(np.full(count,300.),grid,False)
        for tau in [.0008,.002,.004,.008]:
            libs=[]
            for k,(lib,gridbranch) in enumerate(zip(old,native)):
                # Only homogeneous planes outside the active thermal width at
                # their own pressure are appended to the regular coexistence grid.
                p=lib.phi*R*300;eta=PchipInterpolator(grid,gridbranch.eta,axis=0)(np.clip(p,grid[0],grid[-1]))
                plane=lib.phi+np.sum((eta-lib.eta)*lib.q,1)
                delta=p/(R*300)-plane
                keep=(delta>14*tau)|(p<grid[0])|(p>grid[-1])
                libs.append(joined(gridbranch,lib.subset(keep)))
            off=np.mean([np.median(ref.phi-fields(m,ref.eta,tau)[0]) for m,ref in zip(libs,[l,g])])
            offset_models=[Library(m.eta,m.phi+off,m.q,m.boundary) for m in libs]
            pred=endpoints(offset_models,[tau,tau],T,P)
            err=abs(pred[:,:2]-expected);score=err.mean()+np.quantile(err,.99)
            hist.append(dict(counts=[len(m.phi) for m in libs],tau=tau,score=score,MAE=err.mean(),max=err.max()))
            if sum(len(m.phi) for m in libs)>5000:continue
            if score<best:
                best=score;data=dict(shared_offset=off,tau=[tau,tau])
                for k,m in enumerate(libs):
                    for key in ('eta','phi','q'):data[key+str(k)]=getattr(m,key)
                np.savez_compressed(out/'supports.npz',**data)
                print(hist[-1],flush=True)
    dump(out/'selection.json',dict(trace=hist,model_sha256=hashlib.sha256((out/'supports.npz').read_bytes()).hexdigest()))
if __name__=='__main__':main()
