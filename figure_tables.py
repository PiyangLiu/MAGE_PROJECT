"""Compute the equilibrium, support-count and branch-error tables used by the figures."""
import argparse
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from cases import CODE, XBIN, npz
from common_fit import library,select_common
from selector import ROOT, R, fields, Library
from native_pr import ties
from validate import endpoints,load_model,reference

PHASES=('liquid','vapor')

def branch_table(lib,tau,d):
    stacks=[]
    for i in range(0,len(d['phi']),120):
        sl=slice(i,i+120)
        phi,q=fields(lib,d['eta'][sl],tau)
        qr=d['q'][sl];pr=d['phi'][sl]
        c=q[:,1:];cr=qr[:,1:]
        stacks.append(pd.DataFrame(dict(phi_reference=pr,phi_MAGE=phi,
            phi_relative_error=abs(phi-pr)/np.maximum(abs(pr),1e-12),
            concentration_relative_error=np.linalg.norm(c-cr,axis=1)/np.linalg.norm(cr,axis=1),
            energy_absolute_error_J_mol=abs(q[:,0]/c.sum(1)-qr[:,0]/cr.sum(1)))))
    return pd.concat(stacks,ignore_index=True)

def tests(case,phase):
    if case=='gerg':
        return npz(ROOT/f'reference_gerg/data/branch_{phase}.npz')
    if case=='noniso':
        return npz(CODE/f'figure4_nonisothermal/branch_data/tests/test_{phase}.npz')
    a=npz(CODE/f'figure3_support_compression/binary_{phase}_pools.npz')
    return {k[5:]:v for k,v in a.items() if k.startswith('test_')}

def table_frame(case,mods,tau):
    frames=[]
    for ph,m,t in zip(PHASES,mods,tau):
        d=tests(case,ph)
        f=branch_table(m,t,d)
        f.insert(0,'branch',ph); f['state_index']=np.arange(len(f))
        f['T_K']=d['T'];f['input_pressure_Pa']=d['P']
        frames.append(f)
    return pd.concat(frames,ignore_index=True)

def write(frame,where):
    where.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(where,index=False)

def build(out, models_root=ROOT/"models"):
    sizes=[];curves=[]
    for case,fig in [('binary','Figure2'),('noniso','Figure3'),('gerg','Figure4')]:
        mods,tau=load_model(models_root/case)
        branch=table_frame(case,mods,tau)
        write(branch,out/fig/f'{case}_branch_errors.csv')
        if case=='noniso':
            curves4=[]
            for t in [295.,310.,325.,340.,350.]:
                temp=np.full(80,t);p=np.linspace(1e6,7e6,len(temp))
                xr,yr=reference(temp,p)
                pred=endpoints(mods,tau,temp,p)
                curves4.append(pd.DataFrame(dict(T_K=t,P_Pa=p,x_reference=xr,y_reference=yr,x_MAGE=pred[:,0],y_MAGE=pred[:,1],residual_Pa=pred[:,2])))
            write(pd.concat(curves4),out/fig/'five_isotherms.csv')
            continue
        if case=='gerg':continue
        src=ROOT/'libraries/binary.npz'; libs,tt,off=library(case,src)
        ptab=pd.read_csv(models_root/'binary/confirmation/coexistence.csv')
        T=ptab['T'].to_numpy();p=ptab.P_Pa.to_numpy()
        ref,_=ties(T,p,False)
        pressures=np.column_stack([fields(m,ref.eta,t)[0]*R*T for m,t in zip(mods,tau)])
        f=ptab.copy()
        f['liquid_pressure_at_reference_dual_Pa']=pressures[:,0]
        f['vapor_pressure_at_reference_dual_Pa']=pressures[:,1]
        f['pressure_gap_at_reference_dual_Pa']=np.abs(np.diff(pressures,axis=1).ravel())
        write(f,out/fig/'coexistence_midpoints.csv')
        targets=iter([60,125,250,500,1000,1800,2600,3100,3300]);goal=next(targets)
        snapshots=[]
        def capture(masks):
            nonlocal goal
            if sum(m.sum() for m in masks)>=goal:
                snapshots.append([m.copy() for m in masks]);goal=next(targets,float('inf'))
        with tempfile.TemporaryDirectory() as temp:
            select_common(case,str(src),Path(temp)/'selection',initial_fraction=.019,on_expansion=capture)
        variants=[('expansion',[Library(l.eta[m],l.phi[m]+off,l.q[m],l.boundary[m]) for l,m in zip(libs,mask)],tt) for mask in snapshots]
        for kind,models,temps in variants+[('selected',mods,tau)]:
            n=sum(len(m.phi) for m in models)
            pred=endpoints(models,temps,T,p)
            both=np.stack([abs(pred[:,j]-ptab[k]) for j,k in enumerate(['x_reference','y_reference'])])
            f=ptab[['T','P_Pa','x_reference','y_reference']].copy();f['total_supports']=n;f['model']=kind
            f['x_MAGE']=pred[:,0];f['y_MAGE']=pred[:,1];f['residual_Pa']=pred[:,2];curves.append(f)
            for j,(phase,m,t) in enumerate(zip(PHASES,models,temps)):
                df=branch_table(m,t,tests('binary',phase))
                sizes.append(dict(model=kind,total_supports=n,branch_supports=len(m.phi),branch=phase,
                      mean_relative_potential_error=df.phi_relative_error.mean(),
                      mean_relative_concentration_error=df.concentration_relative_error.mean(),composition_MAE=both[j].mean()))
    write(pd.concat(curves),out/'SupportCount'/'coexistence_by_size.csv')
    write(pd.DataFrame(sizes),out/'SupportCount'/'errors_by_size.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    with threadpool_limits(1):build(p.parse_args().out)
