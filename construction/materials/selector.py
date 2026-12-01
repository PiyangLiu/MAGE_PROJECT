"""Material candidate preselection and native tangent arithmetic."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial import cKDTree

R = 8.31446261815324
import sys
sys.path.append(str(Path(__file__).resolve().parents[2]))
ROOT = Path(__file__).resolve().parent
def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')

@dataclass
class Library:
    eta: np.ndarray
    phi: np.ndarray
    q: np.ndarray
    boundary: np.ndarray

    def subset(self, ids):
        return Library(self.eta[ids], self.phi[ids], self.q[ids], self.boundary[ids])

    def planes(self, e):
        return e @ self.q.T + (self.phi - (self.eta*self.q).sum(1))

def fields(lib, e, tau, weights=False):
    plane = lib.planes(e)
    high = plane.max(1)
    w = np.exp((plane-high[:,None])/tau)
    total = w.sum(1)
    w /= total[:,None]
    out = (high + tau*np.log(total/len(lib.phi)), w@lib.q)
    return (*out, w) if weights else out

@dataclass
class Calibration:
    eta: np.ndarray
    phi: np.ndarray   # n x 2 independent reference values
    q: np.ndarray     # n x 2 x d on the same dual coordinates
    kind: str         # tie for fixed TP endpoint probes; dual for specified chemical potentials
    components: slice # chemical part of gradient

def risks(data, predictions, gap_scale, gradient_scale):
    values = np.column_stack([p[0] for p in predictions])
    q = np.stack([p[1] for p in predictions], axis=1)
    g = q[:,:,data.components]
    ref = data.q[:,:,data.components]
    x = g/g.sum(2, keepdims=True)
    xr = ref/ref.sum(2, keepdims=True)
    gap = values[:,0]-values[:,1]
    ref_gap = data.phi[:,0]-data.phi[:,1]
    loss = abs(gap-ref_gap)/gap_scale
    composition = np.max(abs(x-xr),axis=(1,2))
    derivative = np.linalg.norm(g-ref,axis=2)/np.maximum(np.linalg.norm(ref,axis=2),1e-12)
    risk = loss + composition/gradient_scale + .05*derivative.max(1)/gradient_scale
    risk += .08*np.max(abs(values-data.phi),axis=1)/gap_scale
    if data.kind == 'dual':
        signed = np.sign(ref_gap)*gap
        risk += 10*(signed<=0) + np.maximum(0,1-signed/np.maximum(abs(ref_gap)*.25,gap_scale))
        bad = signed<=0
    else:
        # Local position of an interface in its chemical-potential normal.
        # Dividing the relative-pressure error by |q_l-q_v| gives its
        # linearized normal displacement. Flatter competition is more sensitive.
        slopes=np.linalg.norm(ref[:,0]-ref[:,1],axis=1)
        risk += loss*np.median(slopes)/np.maximum(slopes,np.median(slopes)*.05)
        bad=(abs(gap-ref_gap)>gap_scale)|(composition>gradient_scale)
    return risk, bad

def measure(data, models, tau, gtol, xtol):
    pred=[fields(m,data.eta,t) for m,t in zip(models,tau)]
    risk,bad=risks(data,pred,gtol,xtol)
    return risk, (int(bad.sum()),float(np.quantile(risk,.98)),float(risk.mean()))

def initial(lib, count):
    coord=(lib.eta-lib.eta.mean(0))/np.where(np.ptp(lib.eta,axis=0)>1e-12,lib.eta.std(0).clip(1e-14),1.)
    dist=np.full(len(coord),np.inf)
    ids=[]
    used=np.zeros(len(coord),bool)
    strata=np.unique(lib.boundary)
    for k in range(count):
        s=strata[k%len(strata)] if len(strata)==1 else (True if k%5!=4 else False)
        allowed=~used & (lib.boundary==s)
        if not allowed.any(): allowed=~used
        j=int(np.argmax(np.where(allowed,dist,-1))) if k else int(np.argmin(np.where(allowed,np.linalg.norm(coord,axis=1),np.inf)))
        ids.append(j)
        used[j]=True
        dist=np.minimum(dist,np.sum((coord-coord[j])**2,axis=1))
    return np.array(ids)

def select(libs,cal,tune,cfg,out):
    out.mkdir(parents=True,exist_ok=False)
    tau=np.broadcast_to(np.asarray(cfg['tau'],float),(2,)).copy()
    ids=[initial(lib,min(cfg['initial'],len(lib.phi))) for lib in libs]
    scales=(cfg['gap'],cfg['composition'])
    trace=[]
    def models(sets):
        return [lib.subset(ix) for lib,ix in zip(libs,sets)]
    def record(stage, sets, metric, accepted=True):
        trace.append(dict(stage=stage,counts=list(map(len,sets)),metric=list(metric),accepted=bool(accepted)))
    risk,metric=measure(cal,models(ids),tau,*scales)
    record('stratified_farthest',ids,metric)
    while sum(map(len,ids)) < cfg['cap']:
        worst=np.argsort(-risk)[:min(32,len(risk))]
        # Rank one-support additions by their exact normalized-LSE response
        # and derivative change at the worst calibration states.
        e=cal.eta[worst]
        sub=Calibration(e,cal.phi[worst],cal.q[worst],cal.kind,cal.components)
        pred=[fields(m,e,t) for m,t in zip(models(ids),tau)]
        added=[]
        for k,lib in enumerate(libs):
            available=np.setdiff1d(np.arange(len(lib.phi)),ids[k])
            batch=min(cfg['batch'],len(available),(cfg['cap']-sum(map(len,ids)))//2)
            if not batch: added.append([]);continue
            m=len(ids[k]); pk,qk=pred[k]
            plane=lib.subset(available).planes(e)
            # Candidate shortlist across risk neighbourhoods; use cap on local
            # multiplicity and re-score using both branches.
            near=np.argsort(-plane,axis=1)[:,:max(4,batch//2)]
            choice=np.unique(near)
            rank=[]
            for j in choice:
                logratio=(plane[:,j]-pk)/tau[k]-np.log(m)
                alpha=np.exp(-np.logaddexp(0,-logratio))
                updated=(pk+tau[k]*(np.logaddexp(0,logratio)-np.log1p(1/m)),qk+alpha[:,None]*(lib.q[available[j]]-qk))
                trial=pred.copy();trial[k]=updated
                new,_=risks(sub,trial,*scales)
                improvement=np.clip(risk[worst]-new,-1000,1000)
                rank.append(np.mean(improvement)+.1*np.max(improvement))
            order=available[choice[np.argsort(-np.asarray(rank),kind='stable')]]
            added.append(order[:batch])
        if not any(len(a) for a in added):break
        ids=[np.r_[ix,np.asarray(a,int)] for ix,a in zip(ids,added)]
        risk,metric=measure(cal,models(ids),tau,*scales)
        record('margin_expand',ids,metric)
        if metric[0]==0 and sum(map(len,ids))>=cfg['floor']:break
    baseline=metric
    for size in (max(1,cfg['batch']//2),1):
        removal=[]
        for lib,ix,t in zip(libs,ids,tau):
            _,_,w=fields(lib.subset(ix),cal.eta,t,True)
            influence=(w*(1+np.minimum(risk,20))[:,None]).max(0)
            removal.append(np.delete(ix,np.argsort(influence,kind='stable')[:min(size,len(ix)-2)]))
        r,new=measure(cal,models(removal),tau,*scales)
        accept=new[0]<=metric[0] and new[1]<=baseline[1]*1.025 and new[2]<=baseline[2]*1.025
        record('prune',removal,new,accept)
        if accept:ids,risk,metric=removal,r,new
    options=[]
    for scale in cfg.get('factors',[.8,1.,1.2]):
        t=tau*scale
        _,mcal=measure(cal,models(ids),t,*scales)
        _,mtune=measure(tune,models(ids),t,*scales)
        options.append(((mcal[0]+mtune[0],max(mcal[1],mtune[1]),mcal[2]+mtune[2]),t))
        record('tau_tuning',ids,mtune)
    score,tau=min(options,key=lambda pair:pair[0])
    archive={'tau':tau}
    for k,(lib,ix) in enumerate(zip(libs,ids)):
        m=lib.subset(ix)
        archive.update({f'eta{k}':m.eta,f'phi{k}':m.phi,f'q{k}':m.q,f'index{k}':ix})
    path=out/'supports.npz'
    np.savez_compressed(path,**archive)
    dump(out/'selection.json',{'configuration':cfg,'trace':trace,'support_counts':list(map(len,ids)),
        'model_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'tau':tau.tolist()})
    return models(ids),tau
