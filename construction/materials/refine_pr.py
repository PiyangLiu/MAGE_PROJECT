"""Offline native-tangent exchanges on grids with boundary coverage; rank by TP endpoint errors."""
import argparse,hashlib
import numpy as np
from cases import PHASES,joined
from native_pr import ties
from selector import ROOT,R,dump,fields,Library
from validate import endpoints,load_model
from threadpoolctl import threadpool_limits

def pool(name,nt,npress):
    # Extend both axes so edge queries see two-sided thermal kernels.
    t=np.linspace(291.,354.,nt) if nt>1 else np.array([300.])
    p=np.geomspace(.77e6,8.0e6,npress) if nt>1 else np.geomspace(.44e6,5.6e6,npress)
    tt,pp=np.meshgrid(t,p,indexing='ij')
    return ties(tt.ravel(),pp.ravel(),nt>1,extension=True)
def run(name,source,output):
    rng=np.random.default_rng(711804)
    T=rng.uniform(295,350,384) if name=='noniso' else np.full(384,300.)
    P=rng.uniform(*( (.55e6,4.95e6) if name=='binary' else (1e6,7e6)),len(T))
    native=ties(T,P,name=='noniso')
    e=(native[0].eta+native[1].eta)*.5
    xr,yr=[l.q[:,1]/l.q[:,1:].sum(1) for l in native]
    base,_=load_model(source)
    retained=[]
    from cases import setup
    libs,_,_=setup(name)
    with np.load(source/'supports.npz') as a:
        retained=[lib.subset(ix[~full.boundary[a[f'index{k}']]]) for k,(lib,full) in enumerate(zip(base,libs)) for ix in [np.arange(len(lib.phi))]]
    phases=[((1,768),(1,768))] if name=='binary' else [((32,64),(36,54)),((48,42),(32,62)),((56,36),(44,46)),((40,50),(32,64))]
    taus=[.001,.005,.02,.06] if name=='binary' else [.08,.18,.38,.75,1.4,2.5]
    results=[];best=np.inf
    output.mkdir(parents=True,exist_ok=False)
    for dims in phases:
        grids=[pool(name,*shape)[k] for k,shape in enumerate(dims)]
        models=[joined(g,old) for g,old in zip(grids,retained)]
        if sum(len(m.phi) for m in models)>5000:continue
        for ta in taus:
            for factor in ([1.] if name=='binary' else [.6,1.,1.6]):
                tau=np.array([ta,ta*factor])
                loss=[l.phi-fields(model,e,t)[0] for l,model,t in zip(native,models,tau)]
                shared=float(np.mean(loss))
                calibrated=[Library(m.eta,m.phi+shared,m.q,m.boundary) for m in models]
                pred=endpoints(calibrated,tau,T,P)
                errors=abs(pred[:,:2]-np.c_[xr,yr])
                score=float(errors[:192].mean()+errors[192:].mean()+.15*np.quantile(errors[192:],.95))
                results.append(dict(grids=dims,tau=tau.tolist(),counts=[len(m.phi) for m in models],
                    shared_offset=shared,calibration_MAE=errors[:192].mean(),tuning_MAE=errors[192:].mean(),score=score))
                if score<best:
                    best=score
                    a={'tau':tau,'shared_offset':shared}
                    for k,m in enumerate(models):
                        for key in ('eta','phi','q'):a[key+str(k)]=getattr(m,key)
                    np.savez_compressed(output/'supports.npz',**a)
                    print(name,results[-1],flush=True)
    dump(output/'selection.json',{'native_grid_exchanges':results,'best_score':best,'model_sha256':hashlib.sha256((output/'supports.npz').read_bytes()).hexdigest()})
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('case');a.add_argument('--output',default='grid')
    p=a.parse_args();threadpool_limits(1);run(p.case,ROOT/'generated'/p.case,ROOT/p.output/p.case)
