"""Sample the binary greedy path; check nonisothermal coverage and the LLE deletion control."""
from itertools import product
import argparse
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from selector import ROOT, fields, Library, R, dump
from common_fit import select_common,library
from validate import endpoints,load_model
from cases import lle_states,XBIN,npz
from native_pr import ties

def binary(out):
    src=ROOT/'libraries/binary.npz'
    libs,tt,off=library('binary',str(src));threshold=iter([60,125,250,500,1000,1800,2600,3100,3300]);goal=next(threshold)
    saves=[]
    def capture(masks):
        nonlocal goal
        n=sum(m.sum() for m in masks)
        if n>=goal:
            saves.append([m.copy() for m in masks]);goal=next(threshold,float('inf'))
    select_common('binary',str(src),out/'size_run',initial_fraction=.019,on_expansion=capture)
    test=pd.read_csv(ROOT/'models/binary/confirmation/coexistence.csv')
    t=test['T'].to_numpy();p=test.P_Pa.to_numpy()
    l,g=ties(t,p,False);q=l.eta
    rows=[]
    def assess(mods,tt,label):
        xx,yy,res=endpoints(mods,tt,t,p)[:,:3].T; closed=(res<1e-3)&(xx<yy)
        deficit=[];hard=[]
        for m,tau in zip(mods,tt):
            h=m.planes(q).max(1)
            deficit.append(h-fields(m,q,tau)[0]);hard.append(h)
        rows.append(dict(path=label,total=sum(len(m.phi) for m in mods),branch0=len(mods[0].phi),branch1=len(mods[1].phi),midpoints=len(q),closed=int(closed.sum()),x_MAE=np.abs(xx-test.x_reference).mean(),y_MAE=np.abs(yy-test.y_reference).mean(),mean_deficit_0=deficit[0].mean(),mean_deficit_1=deficit[1].mean(),mean_abs_deficit_difference=np.abs(deficit[0]-deficit[1]).mean(),mean_abs_competition_gap_Pa=np.mean(np.abs(hard[0]-hard[1]-deficit[0]+deficit[1])*R*300)))
    for masks in saves:
        mods=[Library(m.eta[mask],m.phi[mask]+off,m.q[mask],m.boundary[mask]) for m,mask in zip(libs,masks)]
        assess(mods,tt,'nested expansion')
    assess(*load_model(ROOT/'models/binary'),'selected')
    pd.DataFrame(rows).to_csv(out/'binary_support_counts.csv',index=False)

def distance(out):
    # Reference dual coordinates allow a distance in the same metric as selection.
    models,_=load_model(ROOT/'models/noniso')
    tab=pd.read_csv(ROOT/'models/noniso/confirmation/coexistence.csv')
    ref=ties(tab['T'].to_numpy(),tab.P_Pa.to_numpy(),True)
    for k,(m,r) in enumerate(zip(models,ref)):
        scale=np.std(m.eta,axis=0)
        dist,ids=cKDTree(m.eta/scale).query(r.eta/scale)
        tab['nearest_distance_'+str(k)]=dist;tab['nearest_support_'+str(k)]=ids
        tab['nearest_temperature_delta_K_'+str(k)]=abs(-1/(R*m.eta[ids,0])-tab['T'])
    tab.to_csv(out/'noniso_distances.csv',index=False)
    tab.filter(like='distance_').quantile([0,.05,.5,.95,1.]).to_csv(out/'distance_quantiles.csv')
def lle(out):
    model,tau=load_model(ROOT/'models/lle')
    def metrics(models,p):
        t=np.full(len(p),300.)
        v=endpoints(models,tau,t,p);pred=[];exact=[]
        for k,(m,tt,x) in enumerate(zip(models,tau,[XBIN,1-XBIN])):
            pred.append(fields(m,v[:,3:],tt)[1]);exact.append(lle_states(p,np.full(len(p),x)).q)
        c=np.array(pred)[:,:,1:].sum(2);co=np.array(exact)[:,:,1:].sum(2)
        beta=(.5-v[:,0])/(v[:,1]-v[:,0]);s=beta/c[1]/((1-beta)/c[0]+beta/c[1])
        ed=np.array(pred)[:,:,0];er=np.array(exact)[:,:,0]
        err=[abs(v[:,:2]-[XBIN,1-XBIN]),abs(c/co-1),abs(ed-er)/np.maximum(abs(er),1e5),abs(beta-.5),abs(s-.5)]
        return np.array([z for val in err for z in [val.mean(),val.max()]]),bool((v[:,2]<1e-3).all() and (v[:,0]<v[:,1]).all())
    def scores(mm):
        a,b=[metrics(mm,p*1e6) for p in [np.linspace(4.6,5.4,9),np.linspace(4.65,5.35,8)]]
        return np.r_[a[0],b[0]],a[1] and b[1]
    base,_=scores(model);original=model;rows=[]
    idx=[np.arange(len(m.phi)) for m in model]
    probes=[]
    for k,(minimum,seed) in enumerate([(.005,52133),(.8,52134)]):
        u=qmc.Sobol(2,scramble=True,seed=seed).random_base2(13)[:5000]
        probes.append(np.vstack([lle_states((4.5+u[:,0])*1e6,minimum+.195*u[:,1]).eta,lle_states(np.array([4.65,4.85,5.15,5.35])*1e6,np.full(4,[XBIN,1-XBIN][k])).eta]))
    for rnd in range(6):
        candidates=[]
        for e,m,t in zip(probes,model,tau):
            weight=np.max([fields(m,e[i:i+100],t,True)[2].max(0) for i in range(0,len(e),100)],axis=0)
            candidates.append([None,*np.argsort(weight,kind='stable')[:3]])
        options=[]
        for pair in product(*candidates):
            if pair==(None,None):continue
            keep=[ss if j is None else np.delete(ss,j) for ss,j in zip(idx,pair)]
            trial=[m.subset(ix) for m,ix in zip(original,keep)];score,closed=scores(trial)
            # Symmetry makes several reference errors exactly zero. Use an explicit
            # roundoff tolerance only for these near-machine-precision comparisons.
            good=closed and np.all(score<=base+2e-14)
            rows.append(dict(round=rnd+1,trial=[None if j is None else int(ix[j]) for ix,j in zip(idx,pair)],accepted=bool(good)))
            if good:options.append(((sum(j is None for j in pair),max(score/np.maximum(base,2e-14))),keep,trial))
        if not options:break
        _,idx,model=min(options,key=lambda a:a[0])
    holdout=np.arange(16)*.05e6+4.6125e6
    original_values,_=metrics(original,holdout);values,closed=metrics(model,holdout)
    dump(out/'lle_removal.json',dict(base_counts=[len(m.phi) for m in original],reduced_counts=[len(ix) for ix in idx],test_pressures_Pa=holdout.tolist(),closed_all=closed,metrics=['x_abs','density_rel','energy_rel','beta_abs','volume_fraction_abs'],each_metric=['mean','max'],base_values=original_values.tolist(),reduced_values=values.tolist(),retained_indices=[v.tolist() for v in idx],proposals=rows))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='controls');a=ap.parse_args();out=ROOT/a.out;out.mkdir(exist_ok=True)
    threadpool_limits(1);binary(out);distance(out);lle(out)
