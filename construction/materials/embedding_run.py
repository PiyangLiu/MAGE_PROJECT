"""Rerun selection and evaluate SI Note 7 under five isometric embeddings."""
import argparse,sys,importlib.util
import numpy as np
import pandas as pd
from cases import CODE,pr_ties
from native_pr import ties
from selector import ROOT,Library,Calibration,select,fields,dump
from threadpoolctl import threadpool_limits

def main(out):
    from types import ModuleType
    saved=sys.modules.get('mage_core')
    path=CODE/'supplementary_note7_embedding'
    spec=importlib.util.spec_from_file_location('mage_core',path/'mage_core.py')
    module=importlib.util.module_from_spec(spec);sys.modules['mage_core']=module;spec.loader.exec_module(module)
    spec=importlib.util.spec_from_file_location('control',path/'pr_embedding.py')
    control=importlib.util.module_from_spec(spec);spec.loader.exec_module(control)
    sys.modules['mage_core']=saved
    data=[control.sample_phase(p,460,280,400,s) for p,s in [('liquid',202610),('vapour',202611)]]
    p=np.linspace(1.82e6,3.18e6,180)+937.
    a,b=ties(np.full(len(p),300.),p,False)
    shared=a.eta[:,1:]
    # All selection distances and derivatives use the pullback metric of the
    # original two-species coordinates. Test predictions below use ambient planes.
    records=[];baseline=None
    out.mkdir(parents=True,exist_ok=False)
    for dim in (2,3,5,8,10):
        Q=control.orthogonal_embedding(dim);libs=[]
        for ds in data:
            e,f,g,_=ds[0]
            ep=e@Q.T;gp=g@Q.T
            # Quantize only below roundoff to break numerical ties consistently.
            libs.append(Library(np.round(ep@Q,12),f,np.round(gp@Q,9),
                          np.abs(g[:,0]/g.sum(1)-np.median(g[:,0]/g.sum(1)))<.02))
        c=Calibration(np.round(shared@Q.T@Q,12),np.c_[a.phi,b.phi],np.round(np.stack([a.q[:,1:],b.q[:,1:]],1)@Q.T@Q,9),'tie',slice(None))
        def take(i):return Calibration(c.eta[i],c.phi[i],c.q[i],c.kind,c.components)
        cfg=dict(initial=20,floor=100,cap=200,batch=8,tau=.3,gap=.8,composition=.003)
        md=out/str(dim)
        models,tt=select(libs,take(slice(None,None,2)),take(slice(1,None,2)),cfg,md)
        archive=np.load(md/'supports.npz');indices=[archive[f'index{k}'].tolist() for k in range(2)]
        if baseline is None:baseline=indices
        for k,(ds,lib,t) in enumerate(zip(data,models,tt)):
            e,f,g,_=ds[2];ambient=Library(lib.eta@Q.T,lib.phi,lib.q@Q.T,lib.boundary)
            fp,gp=fields(ambient,e@Q.T,t)
            df=pd.DataFrame(dict(reference_phi=f,predicted_phi=fp,
                   gradient_rel_error=np.linalg.norm(gp@Q-g,axis=1)/np.linalg.norm(g,axis=1)))
            df.to_csv(md/f'branch_{k}.csv',index=False)
            records.append(dict(dimension=dim,phase=k,supports=len(lib.phi),samples=len(f),
                identical_indices=indices[k]==baseline[k],phi_MAE=np.mean(abs(fp-f)),gradient_rel_mean=df.gradient_rel_error.mean()))
    frame=pd.DataFrame(records);frame.to_csv(out/'control.csv',index=False)
    print(frame.to_string(index=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='generated/embedding');a=p.parse_args()
    threadpool_limits(1);main(ROOT/a.out)
