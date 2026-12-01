"""Use importance-weighted pressure sections; recheck the whole calibration population each step."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from native_gerg import PHASES,RT,read,GERGTeacher,dynamic_system,native,concat,subset

def construct(a):
    q=read(a.population/'design.npz')
    ref=read(a.population/'reference.npz')
    ids=ref['source_index']
    if len(ids)!=len(q['pressure_Pa']):raise RuntimeError('Incomplete offline reference population')
    rng=np.random.default_rng(19061991)
    selected=rng.choice(len(ids),a.probes,replace=False)
    sel=ids[selected]
    d=dict(phi=q['pressure_Pa'][sel]/RT,eta=ref['eta'][selected],overall_composition=q['composition'][sel],
           split=ref['class'][selected]=='two-phase',importance=q['importance'][sel])
    # Independent tuning includes the entire pressure range in the construction design.
    hold=rng.random(len(sel))<.23
    f=concat([d,d],['phi','eta','overall_composition']);f['active']=np.repeat([0,1],len(sel))
    e=read(a.fine/'table.npz');e=subset(e,rng.choice(len(e['phi']),a.edges,replace=False))
    he=rng.random(len(e['phi']))<.18
    return d,f,hold,e,he

def full_metrics(m,t,full,d,hold,edge,he,warm,we):
    g,s,_,wu=dynamic_system(m,full,t,False,warm,False)
    ge,se,_,we=dynamic_system(m,edge,t,False,we,False)
    G=g.reshape(2,-1);S=s.reshape(2,-1)
    b=np.argmin(np.where(np.isfinite(G),G,np.inf),axis=0)
    n=G.shape[1];gm=G[b,np.arange(n)]
    label=np.where(d['split'],1.,-1.)
    margin=label*gm
    valid=np.isfinite(margin)
    bad=(margin<0)&valid
    usable=he&np.isfinite(ge)&(se<-.0001)
    end=float(np.mean(np.minimum(abs(ge[usable])/abs(se[usable]),65000)))
    acc=float(np.sum(d['importance'][bad&hold]))
    # Smooth sign-risk term distinguishes different margins at fixed label count.
    unit=np.maximum(.12,abs(S[b,np.arange(n)])*310.)
    risk=np.minimum(2.,np.maximum(0.,.55-margin[hold&valid]/unit[hold&valid]))
    v=float(d['importance'][hold&valid]@risk)
    stat=dict(held_wrong=int(sum(hold&bad)),held_weighted_wrong=acc,held_inverses_missing=int(sum(hold&~valid)),
              upper_endpoint_Pa=end,continuous_risk=v)
    score=acc+.09*v+end/1400.
    return G,S,ge,se,wu,we,stat,score

def solve(a):
    t=GERGTeacher();d,full,hold,edge,he=construct(a)
    model=read(a.base);n=len(d['phi']);sg=np.where(d['split'],1.,-1.);w=d['importance']
    npar=sum(len(model[p+'_phi']) for p in PHASES)
    limit=np.r_[np.full(npar,a.trust),np.full(3*npar,a.move)]
    a.out.mkdir(exist_ok=False,parents=True)
    trace=[];warm=we=None;best=np.inf
    metrics=full_metrics(model,t,full,d,hold,edge,he,warm,we)
    trust=1.
    for it in range(a.rounds+1):
        G,S,ge,se,warm,we,stats,score=metrics
        stats=dict(step=it,score=score,trust=trust,**stats)
        trace.append(stats);print(stats,flush=True)
        (a.out/'trace.json').write_text(json.dumps(trace,indent=2))
        if score<best:
            best=score;np.savez_compressed(a.out/'supports.npz',**model)
        if it==a.rounds:break
        gm=np.min(np.where(np.isfinite(G),G,np.inf),0)
        roi=np.flatnonzero(~hold&np.isfinite(gm)&(sg*gm<1900.))
        order=np.r_[roi,n+roi];nr=len(roi)
        gg,sl,J,ew=dynamic_system(model,subset(full,order),t,True,warm[order])
        gs=gg.reshape(2,nr);br=np.argmin(np.where(np.isfinite(gs),gs,np.inf),0)
        ke=np.flatnonzero(~he&np.isfinite(ge)&(se<-.0001))
        _,_,E,_=dynamic_system(model,subset(edge,ke),t,True,we[ke])
        den=np.maximum(.16,620*abs(se[ke]))
        blocks=[E.multiply((1/den)[:,None])]
        biases=[ge[ke]/den];weights=[np.full(len(ke),a.edge_weight)];hinges=[np.zeros(len(ke),bool)]
        for k in (0,1):
            ix=np.flatnonzero(np.isfinite(gs[k])&(d['split'][roi]|(br==k)))
            j=k*nr+ix
            magnitude=np.sqrt((J[j].multiply(limit)).power(2).sum(1)).A1
            scale=np.maximum.reduce([np.full(len(j),.20),.035*magnitude,abs(sl[j])*350.])
            label=sg[roi[ix]]
            blocks.append(J[j].multiply((-label/scale)[:,None]))
            biases.append(.15-label*gg[j]/scale)
            weights.append(w[roi[ix]]);hinges.append(np.ones(len(j),bool))
        A=sparse.vstack(blocks).multiply(limit).tocsr();y=np.concatenate(biases);wt=np.concatenate(weights);h=np.concatenate(hinges)
        norm=np.maximum(np.sqrt(A.multiply(np.sqrt(wt)[:,None]).power(2).sum(0)).A1,.20)
        A=A.multiply(1/norm).tocsr();AT=A.T.tocsr()
        def loss(x):
            r=A@x+y;r[h]=np.maximum(r[h],0.)
            z=np.clip(r,-2.,2.)
            return wt@(z*(r-.5*z))+.0005*x@x,AT@(wt*z)+.001*x
        opt=minimize(loss,np.zeros(len(norm)),jac=True,method='L-BFGS-B',bounds=list(zip(-norm*trust,norm*trust)),options=dict(maxiter=280,ftol=1e-12))
        delta=limit*opt.x/norm
        options=[]
        for factor in [1.,.32]:
            trial=native(model,delta*factor,t,True)
            ev=full_metrics(trial,t,full,d,hold,edge,he,warm,we)
            options.append((ev[-1],factor,trial,ev))
            if ev[-1]<score*.982:break
        value,factor,trial,ev=min(options,key=lambda v:v[0])
        if value>score*1.04 and trust>.10:
            trust*=.43
        else:
            trust=min(1.,trust*(1.12 if factor==1. else .78))
            model,metrics=trial,ev
        trace[-1]['trial_scores']=[(v[1],v[0]) for v in options]
        (a.out/'trace.json').write_text(json.dumps(trace,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--population',type=Path,default=Path('pressure_population'));p.add_argument('--fine',type=Path,default=Path('fine_upper'))
    p.add_argument('--probes',type=int,default=64000);p.add_argument('--edges',type=int,default=9000)
    p.add_argument('--rounds',type=int,default=10);p.add_argument('--trust',type=float,default=280.);p.add_argument('--move',type=float,default=.9)
    p.add_argument('--edge-weight',type=float,default=.27)
    with threadpool_limits(1):solve(p.parse_args())
