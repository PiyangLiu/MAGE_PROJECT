"""Compute classifications using model-only equilibria; emit all inputs and predictions."""
import argparse
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from cases import CODE,POOL,npz,XBIN,PREOS
from selector import ROOT,R,Library,fields,dump
from threadpoolctl import threadpool_limits

def load_model(folder):
    a=npz(folder/'supports.npz')
    return [Library(a[f'eta{k}'],a[f'phi{k}']+float(a.get('shared_offset',0.)),a[f'q{k}'],np.ones(len(a[f'phi{k}']),bool)) for k in range(2)],a['tau']
def endpoints(models,tau,T,P):
    # Initial guesses come solely from temperature and pressure of stored supports.
    a=models[0];temp=-1/(R*a.eta[:,0]);pressure=a.phi*R*temp
    coords=np.c_[temp/15,pressure/2e6]
    tree=cKDTree(coords)
    start=a.eta[tree.query(np.c_[T/15,P/2e6])[1]].copy()
    start[:,0]=-1/(R*T)
    parts=[]
    for i in range(0,len(P),96):
        e=start[i:i+96];p=P[i:i+96];t=T[i:i+96]
        for step in range(28):
            pred=[fields(m,e,v) for m,v in zip(models,tau)]
            f=np.stack([v[0]-p/(R*t) for v in pred],1)
            if abs(f).max()<3e-10:break
            J=np.stack([v[1][:,1:] for v in pred],1)
            change=np.einsum('nij,nj->ni',np.linalg.pinv(J),f)
            e[:,1:]-=change/np.maximum(1.,abs(change).max(1)/.3)[:,None]
        pred=[fields(m,e,v) for m,v in zip(models,tau)]
        x,y=[v[1][:,1]/v[1][:,1:].sum(1) for v in pred]
        residual=np.maximum(*[abs(v[0]*R*t-p) for v in pred])
        parts.append(np.c_[x,y,residual,e])
    return np.concatenate(parts)
def reference(T,P):
    eos=PREOS(); rows=[]
    for t,p in zip(T,P):
        for guess in [(.05,.8),(.15,.92),(.25,.7),(.02,.55)]:
            v=eos.binary_vle(t,p,guess)
            x,y=v['x'][0],v['y'][0]
            if v['success'] and y-x>.001:break
        else:raise ValueError(f'PR root failed at {t} {p}')
        rows.append((x,y))
    return np.array(rows).T
def classify(x,y,z):
    return np.where(z<x,0,np.where(z>y,2,1))

def binary(name,models,tau,folder,seed,n=2000):
    rng=np.random.default_rng(seed)
    T=rng.uniform(295.,350.,n) if name=='noniso' else np.full(n,300.)
    p_range={'noniso':(1e6,7e6),'binary':(.55e6,4.95e6),'lle':(4.5e6,5.5e6)}[name]
    P=rng.uniform(*p_range,n);z=rng.uniform(0,1,n)
    result=endpoints(models,tau,T,P)
    xx,yy,res=result[:,:3].T
    xr,yr=(np.full(n,XBIN),np.full(n,1-XBIN)) if name=='lle' else reference(T,P)
    ref=classify(xr,yr,z);pred=classify(xx,yy,z)
    closed=(res<1e-3)&(yy>xx)
    match=closed & (pred==ref)
    frame=pd.DataFrame(dict(T=T,P_Pa=P,z=z,x_reference=xr,y_reference=yr,x_MAGE=xx,y_MAGE=yy,
        reference_label=ref,predicted_label=pred,endpoint_pressure_residual_Pa=res,phase_match=match))
    frame.to_csv(folder/'pointwise.csv',index=False)
    summary=dict(rows=n,matches=int(match.sum()),classes=np.bincount(ref,minlength=3).tolist(),
        endpoint_pressure_closed=int(closed.sum()),endpoint_x_MAE=float(abs(xx-xr).mean()),endpoint_y_MAE=float(abs(yy-yr).mean()))
    if name in ('binary','noniso'):
        if name=='binary':
            pg=np.linspace(.55e6,4.95e6,45)
            P=(pg[1:]+pg[:-1])*.5;T=np.full(len(P),300.);xr,yr=reference(T,P)
        else:
            grid=pd.read_csv(CODE/'figure4_nonisothermal/branch_data/data/vle_blind_18204.csv')
            T=grid['T'].to_numpy();P=grid.P_MPa.to_numpy()*1e6;xr=grid.x_pr;yr=grid.y_pr
        xx,yy,res=endpoints(models,tau,T,P)[:,:3].T
        pd.DataFrame(dict(T=T,P_Pa=P,x_reference=xr,y_reference=yr,x_MAGE=xx,y_MAGE=yy,residual_Pa=res)).to_csv(folder/'coexistence.csv',index=False)
        summary['paper_coexistence']=dict(rows=len(T),closed=int(((res<1e-3)&(xx<yy)).sum()),x_MAE=float(np.mean(abs(xr-xx))),y_MAE=float(np.mean(abs(yr-yy))))
    return summary

def six(models,tau,folder):
    d=npz(CODE/'supplementary_note6_sixcomponent/data/confirmatory.npz')
    out=[fields(m,d['eta'],t) for m,t in zip(models,tau)]
    values=np.column_stack([r[0] for r in out]);label=np.argmax(values,axis=1)
    table={'phase_reference':d['phase'],'phase_MAGE':label,'phase_match':d['phase']==label}
    for j in range(6):table[f'eta{j}']=d['eta'][:,j]
    for k,ph in enumerate(('liquid','vapor')):
        table[f'{ph}_reference_Pa']=d['P_'+ph];table[f'{ph}_MAGE_Pa']=values[:,k]*R*300
        table[f'{ph}_concentration_rel']=np.linalg.norm(out[k][1]-d['q_'+ph],axis=1)/np.linalg.norm(d['q_'+ph],axis=1)
    pd.DataFrame(table).to_csv(folder/'pointwise.csv',index=False)
    return dict(rows=len(label),matches=int(np.sum(label==d['phase'])),classes=np.bincount(d['phase']).tolist(),
                min_reference_margin_Pa=float(min(abs(d['P_liquid']-d['P_vapor']))))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--run',default='runs');p.add_argument('--seed',type=int,default=84517310);p.add_argument('--name',default='confirmation')
    a=p.parse_args();threadpool_limits(1)
    modeldir=ROOT/a.run/a.case; folder=modeldir/a.name;folder.mkdir(exist_ok=False)
    m,t=load_model(modeldir)
    result=six(m,t,folder) if a.case=='six' else binary(a.case,m,t,folder,a.seed)
    dump(folder/'result.json',result);print(a.case,result,flush=True)
