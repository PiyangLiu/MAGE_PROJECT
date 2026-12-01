"""MAGE support selection from an offline thermodynamic tangent library.

The same subset loop, normalized-LSE marginal, drift guard, deletion rollback
and tuning rule are executed for each material. No test table is an argument.
"""
import argparse,hashlib,json
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from selector import ROOT,Library,fields,initial,dump,R
from cases import CODE,POOL,PHASES,npz,lle_states,XBIN
from native_pr import ties
from native_brine import pair
from validate import endpoints
from brine_chart import inverse,values

def gerg_source():
    return ROOT/'reference_gerg'

def library(name,source):
    path=Path(source) if source else ROOT/'libraries'/f'{name}.npz'
    a=npz(path)
    branches=[Library(a[f'eta{k}'],a[f'phi{k}'],a[f'q{k}'],np.zeros(len(a[f'phi{k}']),bool)) for k in (0,1)]
    return branches,a['tau'],float(a.get('shared_offset',0.))

def probes(name,part):
    rng=np.random.default_rng(740058+part)
    if name in ('binary','noniso','lle','brine','embedding'):
        n=240 if name=='brine' else 384
        u=rng.random((n,3))
        t=np.full(n,300.)
        if name=='brine':
            t=295+128*u[:,0];p=1e6*45**u[:,1];m=.05+4.95*u[:,2]
            p[::4]=1e6*(25+20*u[::4,1]);m[::4]=4+u[::4,2]
            l,g=pair(t,p,m)
        elif name=='lle':
            p=4.5e6+u[:,0]*1e6;l,g=[lle_states(p,np.full(n,x)) for x in (XBIN,1-XBIN)]
        else:
            if name=='noniso':t=295+55*u[:,0]
            lo,hi={'binary':(.55,4.95),'embedding':(1.82,3.18),'noniso':(1.,7.)}[name]
            p=1e6*(lo+(hi-lo)*u[:,1]);l,g=ties(t,p,name=='noniso')
        if name=='embedding':
            for m in (l,g):m.eta=m.eta[:,1:];m.q=m.q[:,1:]
        return dict(eta=(l.eta+g.eta)*.5,T=t,P=p,l=l,g=g)
    if name=='six':
        data=npz(CODE/'supplementary_note6_sixcomponent/data/validation.npz')
        ix=np.arange(part,len(data['eta']),2)
        return dict(eta=data['eta'][ix],label=data['phase'][ix],gap=abs(data['phi_liquid'][ix]-data['phi_vapor'][ix]))
    if name=='gerg':
        d=npz(gerg_source()/'data'/('calibration.npz' if part==0 else 'tuning.npz'))
        i=np.arange(0,len(d['split']),4)
        return dict(eta=d['eta'][i,0],P=d['pressure_Pa'][i],z=d['composition'][i],label=d['split'][i])
    # The ternary PR calibration flashes are independent of both trajectories.
    import sys
    sys.path.insert(0,str(POOL/'ternary_solver_src'))
    from thermo import PengRobinsonFlash
    eos=PengRobinsonFlash();e=[];labels=[];zlist=[];plist=[]
    zpool=rng.dirichlet([.8,.6,.8],144)@np.array([[.04,.08,.88],[.15,.15,.70],[.65,.20,.15]])
    for p,z in zip(rng.uniform(2e6,3.2e6,144),zpool):
        f=eos.flash(p,z);nu=eos.chemical_potential_coordinate(p,z,f)
        e.append(np.r_[-1/(R*320.),nu]);labels.append(f['phase']=='two');zlist.append(z);plist.append(p)
    return dict(eta=np.array(e),P=np.array(plist),z=np.array(zlist),label=np.array(labels))

def physical(name,models,tau,off,q):
    calibrated=[Library(m.eta,m.phi+off,m.q,m.boundary) for m in models]
    if name=='six':
        f=[fields(m,q['eta'],t)[0] for m,t in zip(models,tau)]
        gap=f[0]-f[1]
        return int(np.sum((gap<0)!=q['label'])),float(np.maximum(0,1-abs(gap)/q['gap']).mean())
    if name in ('gerg','flow'):
        import sys
        sys.path.insert(0,str(gerg_source()/'programs'))
        from gerg_local_kkt_solver import LocalMAGE
        a={'tau':float(tau[0]),'shared_offset':off}
        for p,m,t in zip(PHASES,models,tau):
            for key in ('eta','phi','q'):a[p+'_'+key]=getattr(m,key)
            a['tau_'+p]=float(t);a[p+'_support_weights']=np.full(len(m.phi),1/len(m.phi))
        solver=LocalMAGE(a);bad=0;deficits=[]
        for p,z,split in zip(q['P'],q['z'],q['label']):
            try:
                res=solver.solve(p,z)
            except (ArithmeticError,RuntimeError,ValueError,np.linalg.LinAlgError):
                bad+=1;deficits.append(1.)
                continue
            bad+=int(not(res['success'] and ((res['class']=='two-phase')==split)))
            slack=(min(res['beta'],1-res['beta'])/.01 if split else
                   (p-(res['p_vapor'] if res['saturation']<.5 else res['p_liquid']))/1000)
            deficits.append(max(0.,1-slack))
        return bad,float(np.mean(deficits))
    l,g=q['l'],q['g']
    if name=='brine':
        # At fixed liquid salt/water ratio the bubble point is determined by
        # two pressures and one ratio. Both sides of this physical boundary
        # are guarded here; the final TPz flash uses independently solved KKT.
        x=l.q[:,1:]/l.q[:,1:].sum(1)[:,None];y=g.q[:,1:]/g.q[:,1:].sum(1)[:,None]
        err=[]
        for i in range(0,len(x),48):
            s=slice(i,i+48);sr=x[s,2]/x[s,1];phi=l.phi[s]
            e=inverse(l.eta[s],models,tau,off,phi,sr)
            f,_,prop=values(e,models,tau,off,phi,sr,False)
            dx=abs(prop[0][2][:,0]-x[s,0])
            width=(y[s,0]-x[s,0])*1e-5
            err.extend(np.where(abs(f).max(1)>1e-7,1e6,dx/width))
        v=np.array(err);return int(sum(v>=1)),float(v.mean())
    if name=='embedding':
        p=[fields(m,q['eta'],t)[0] for m,t in zip(models,tau)]
        d=abs(p[0]-p[1]);return 0,float(d.mean())
    result=endpoints(calibrated,tau,q['T'],q['P'])
    def comp(m):return m.q[:,1]/m.q[:,1:].sum(1)
    x,y=comp(l),comp(g)
    # Opposite sides of each reference endpoint are included equally.
    width={'binary':.0004,'noniso':.0008,'lle':.0001}[name]
    z=np.stack([x-width,x+width,y-width,y+width],1)
    def labels(a,b):return (z>=a[:,None]).astype(int)+(z>b[:,None]).astype(int)
    wrong=labels(x,y)!=labels(result[:,0],result[:,1])
    wrong|=(result[:,2]>.001)[:,None]
    return int(wrong.sum()),float((abs(x-result[:,0])+abs(y-result[:,1])).mean()/(2*width))

def select_common(name,source,out,geometry=None,initial_fraction=.90,on_expansion=None):
    libs,tau,off=library(name,source);cal,tune=[probes(name,k) for k in (0,1)]
    # Drift scale is in Massieu units. Tighter limits apply to weakly separated
    # branches. Coverage is checked on the same dual coordinates for both phases.
    tol={'binary':.018,'noniso':.035,'lle':.003,'flow':.018,'six':.055,'brine':.014,'gerg':.008,'embedding':.06}[name]
    init=[];full=[]
    guard_eta=cal['eta']
    if geometry is not None:
        guard_eta=np.vstack([guard_eta,npz(Path(geometry))['eta']])
        tol=min(tol,.0001)
    for m,t in zip(libs,tau):
        dev=m.eta.std(0);dev=np.where(dev>1e-11,dev,1.)
        dist=cKDTree(cal['eta']/dev).query(m.eta/dev)[0]
        m.boundary=dist<=np.quantile(dist,.65)
        init.append(initial(m,max(3,int(initial_fraction*len(m.phi)))))
        chunks=[fields(m,guard_eta[i:i+192],t,True) for i in range(0,len(guard_eta),192)]
        full.append(tuple(np.concatenate(items) for items in zip(*chunks)))
    masks=[np.isin(np.arange(len(m.phi)),ix) for m,ix in zip(libs,init)]
    baseline=physical(name,libs,tau,off,cal)
    trace=[]
    def drift(ms):
        changes=[];parts=[]
        for (p,q,w),mask,t in zip(full,ms,tau):
            occupied=(w@mask.astype(float)).clip(1e-280)
            changes.append(t*(np.log(occupied)-np.log(mask.mean())))
            parts.append(occupied)
        return changes[0]-changes[1],parts
    def build(ms):return [lib.subset(mask) for lib,mask in zip(libs,ms)]
    def note(stage,ms,bad,ok):
        trace.append(dict(stage=stage,counts=[int(m.sum()) for m in ms],metric=bad,accepted=bool(ok)))
    def acceptable(ms):
        gap,_=drift(ms);scale=float(np.quantile(abs(gap),.99))
        if scale>tol or abs(gap).max()>6*tol:
            return False,dict(gap_p99=scale)
        ph=physical(name,build(ms),tau,off,cal)
        ok=ph[0]<=baseline[0] and ph[1]<=max(baseline[1]*1.04,baseline[1]+.0005)
        return ok,dict(gap_p99=scale,physical=list(ph))
    iteration=0
    while True:
        ok,s=acceptable(masks);note('initial' if iteration==0 else 'expand',masks,s,ok)
        if on_expansion is not None:on_expansion(masks)
        if ok:break
        gap,masses=drift(masks)
        if all(m.all() for m in masks):raise RuntimeError('Full starting library failed its own checks')
        worst=np.argsort(-abs(gap))[:48];remaining=max((~m).sum() for m in masks)
        batch=max(1,min(24,int(np.ceil(remaining/4))))
        for k,(mask,(_,_,w),mass,t) in enumerate(zip(masks,full,masses,tau)):
            avail=np.flatnonzero(~mask)
            if not len(avail):continue
            weights=w[np.ix_(worst,avail)]
            adjustment=t*(np.log1p(weights/mass[worst,None])-np.log1p(1/mask.sum()))
            gain=abs(gap[worst,None])-abs(gap[worst,None]+(1-2*k)*adjustment)
            rank=(gain.mean(0)+.25*gain.max(0))+.02*tol*weights.max(0)
            mask[avail[np.argsort(-rank,kind='stable')[:batch]]]=True
        iteration+=1
    for size in (4,1):
        trial=[m.copy() for m in masks]
        for k,(mask,(_,_,w)) in enumerate(zip(masks,full)):
            used=np.flatnonzero(mask);importance=w[:,used].max(0)
            trial[k][used[np.argsort(importance,kind='stable')[:size]]]=False
        ok,s=acceptable(trial);note('prune',trial,s,ok)
        if ok:masks=trial
    models=build(masks)
    # Compare three nearby positive smoothing scales on independent tuning data,
    # with the same calibration guard used for pruning.
    options=[]
    full_tuning=physical(name,libs,tau,off,tune)
    for factor in [1.,.999,1.001]:
        t=tau*factor;cc=physical(name,models,t,off,cal);vv=physical(name,models,t,off,tune)
        valid=cc[0]<=baseline[0] and vv[0]<=full_tuning[0]
        if geometry is not None and factor!=1.:
            increments=[]
            for i in range(0,len(guard_eta),192):
                e=guard_eta[i:i+192]
                delta=[fields(m,e,tt)[0]-full[k][0][i:i+192] for k,(m,tt) in enumerate(zip(models,t))]
                increments.extend(abs(delta[0]-delta[1]))
            valid=valid and np.quantile(increments,.99)<=tol and max(increments)<=6*tol
        options.append(((not valid,cc[0]+vv[0],vv[1],cc[1]),t.copy()))
        note('tune',masks,dict(scale=factor,cal=list(cc),tune=list(vv)),valid)
    if all(x[0][0] for x in options):
        masks=[np.ones(len(m.phi),bool) for m in libs];models=libs
        final_tau=tau;note('restore_library',masks,dict(cal=list(baseline),tune=list(full_tuning)),True)
    else:final_tau=min(options,key=lambda pair:pair[0])[1]
    out.mkdir(parents=True,exist_ok=False)
    archive=dict(tau=final_tau,shared_offset=off)
    for i,(m,mask) in enumerate(zip(models,masks)):
        archive['index'+str(i)]=np.flatnonzero(mask)
        for field in ('eta','phi','q'):archive[field+str(i)]=getattr(m,field)
    np.savez_compressed(out/'supports.npz',**archive)
    dump(out/'selection.json',dict(case=name,library_counts=[len(m.phi) for m in libs],selected_counts=[len(m.phi) for m in models],baseline_cal=list(baseline),baseline_tune=list(full_tuning),gap_tolerance=tol,trace=trace,model_sha256=hashlib.sha256((out/'supports.npz').read_bytes()).hexdigest()))
    print(name,[len(m.phi) for m in models],baseline,full_tuning,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('case');ap.add_argument('--source');ap.add_argument('--out',default='common')
    ap.add_argument('--geometry')
    p=ap.parse_args();threadpool_limits(1);select_common(p.case,p.source,ROOT/p.out/p.case,p.geometry)
