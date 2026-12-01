"""Independent homogeneous-branch tests and the local removal control."""
import numpy as np
import pandas as pd
from scipy.stats import qmc
from cases import CODE,POOL,ROOT,npz,lle_states
from validate import load_model,endpoints
from selector import fields,Library,dump
from threadpoolctl import threadpool_limits

def run(model_root=None, output=None):
    threadpool_limits(1)
    out=ROOT/(output or 'checks_final');out.mkdir(parents=True,exist_ok=True)
    rows=[]
    components=[]
    for name in ('binary','noniso','lle','flow'):
        models,tau=load_model(ROOT/(model_root or 'models')/name)
        for k,(model,t,ph) in enumerate(zip(models,tau,('liquid','vapor'))):
            if name=='binary':
                src=npz(CODE/'figure3_support_compression'/f'binary_{ph}_pools.npz')
                d={z:src['test_'+z] for z in ('phi','q','eta')}
            if name=='noniso':d=npz(CODE/'figure4_nonisothermal/branch_data/tests'/f'test_{ph}.npz')
            if name=='flow':
                d=npz(POOL/'ternary_final'/f'test_{ph}.npz')
            if name=='lle':
                u=qmc.Sobol(2,scramble=True,seed=(122,132)[k]).random_base2(13)[:5000]
                lib=lle_states(4.5e6+1e6*u[:,0],(.005,.8)[k]+.195*u[:,1])
                d={z:getattr(lib,z) for z in ('phi','q','eta')}
            data=[];component_errors=[]
            for i in range(0,len(d['phi']),128):
                s=slice(i,i+128);p,q=fields(model,d['eta'][s],t)
                c=q[:,1:];ref=d['q'][s,1:]
                component_errors.append(np.abs(c-ref))
                data.append(np.c_[d['phi'][s],p,np.linalg.norm(c-ref,axis=1)/np.linalg.norm(ref,axis=1)])
            ref,p,c=np.concatenate(data).T
            errors=np.concatenate(component_errors)
            for j,vals in enumerate(errors.T):
                components.append(dict(case=name,branch=k,component_index=j,unit='mol/m3',MAE=float(vals.mean()),max_error=float(vals.max())))
            pd.DataFrame(dict(phi_reference=ref,phi_predicted=p,concentration_gradient_relative_error=c)).to_csv(out/f'{name}_{ph}.csv',index=False)
            rows.append(dict(case=name,branch=k,n=len(p),phi_rel_MAE=np.mean(abs(p-ref)/np.maximum(abs(ref),1e-9)),concentration_rel_mean=c.mean(),concentration_rel_max=c.max()))
    pd.DataFrame(rows).to_csv(out/'branch_summary.csv',index=False)
    pd.DataFrame(components).to_csv(out/'component_errors.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--models');a.add_argument('--out');p=a.parse_args()
    run(p.models,p.out)
