"""Guard and restore represented homogeneous branches using independent offline gradients."""
import argparse,hashlib
import numpy as np
from scipy.stats import qmc
from cases import setup,lle_states,XBIN,npz
from selector import ROOT,fields,dump
from threadpoolctl import threadpool_limits
def main(base='symmetric_seed',destination='generated'):
    threadpool_limits(1)
    libs,cal,tune=setup('lle')
    out=ROOT/destination/'lle';out.mkdir(parents=True,exist_ok=False)
    # Exploit the exact permutation symmetry of the specified regular solution.
    # Apply any selection to both phase branches using conjugate candidates.
    a=npz(ROOT/base/'lle/supports.npz')
    ids=np.union1d(a['index0'],a['index1']);rows=[]
    u=qmc.Sobol(2,scramble=True,seed=38917).random_base2(10)
    query=lle_states(4.5e6+u[:,0]*1e6,.005+.195*u[:,1]);lib=libs[0]
    def evaluate(ix,t):
        p,q=fields(lib.subset(ix),query.eta,t)
        err=np.linalg.norm(q[:,1:]-query.q[:,1:],axis=1)/np.linalg.norm(query.q[:,1:],axis=1)
        phi=np.abs(p-query.phi)/np.maximum(query.phi,1.)
        return np.maximum(err,phi),err
    tau=.012
    scale=lib.eta[:,1:].std(0)
    for _ in range(120):
        score,err=evaluate(ids,tau)
        rows.append(dict(stage='branch_coverage',count=len(ids),max=float(max(score)),mean=float(score.mean())))
        if max(score)<.004 and np.mean(score)<.0008:break
        rank=np.argsort(-score)[:20];available=np.setdiff1d(np.arange(len(lib.phi)),ids)
        distance=((query.eta[rank,None,1:]-lib.eta[available,1:])/scale)**2
        near=available[np.argmin(distance.sum(2),axis=1)]
        ids=np.r_[ids,np.unique(near)]
    old=ids.copy()
    # Keep strength of coexistence and homogeneous scores upon removal.
    for _ in range(6):
        _,_,w=fields(lib.subset(ids),query.eta,tau,True)
        order=np.argsort(w.max(0));accepted=False
        for i in order[:12]:
            proposal=np.delete(ids,i)
            score,_=evaluate(proposal,tau)
            allow=max(score)<.004 and score.mean()<.0008
            rows.append(dict(stage='prune',count=len(proposal),accepted=bool(allow),max=float(max(score))))
            if allow:ids=proposal;accepted=True;break
        if not accepted:break
    u=qmc.Sobol(2,scramble=True,seed=38918).random_base2(9)
    query=lle_states(4.5e6+u[:,0]*1e6,.005+.195*u[:,1])
    score,tau=min([(np.quantile(evaluate(ids,t)[0],.99),t) for t in [.006,.012,.025,.045,.1]])
    archive={'tau':[tau,tau]}
    for k,branch in enumerate(libs):
        m=branch.subset(ids);archive[f'index{k}']=ids
        for nm in ('phi','eta','q'):archive[nm+str(k)]=getattr(m,nm)
    path=out/'supports.npz';np.savez_compressed(path,**archive)
    dump(out/'selection.json',dict(trace=rows,count=len(ids),tau=tau,before_prune=len(old),
         sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    print('LLE',len(old),len(ids),tau,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',default='symmetric_seed');p.add_argument('--out',default='generated')
    a=p.parse_args();main(a.base,a.out)
