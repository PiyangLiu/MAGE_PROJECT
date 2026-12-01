"""Active-set gas/brine TPz solve with zero gas salt. All labels require a physical witness."""
import argparse
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from threadpoolctl import threadpool_limits
from cases import POOL,npz
from selector import ROOT,R,fields,dump
from validate import load_model

def equations(e,t,p,z,models,tau,mode,jacobian):
    props=[]
    for lib,tt in zip(models,tau):
        phi,q,w=fields(lib,e,tt,True)
        c=q[:,1:];rho=c.sum(1);x=c/rho[:,None];H=None
        if jacobian:
            # Centre at the weighted mean to avoid cancellation in brine water density.
            H=np.empty((len(e),3,3))
            for j in range(3):
                H[:,:,j]=(w*(lib.q[None,:,1+j]-c[:,j,None]))@lib.q[:,1:]/tt
            H=(H-x[:,:,None]*H.sum(1)[:,None,:])/rho[:,None,None]
        props.append((phi,c,x,H))
    pl,cl,x,dx=props[0];pg,cg,y,dy=props[1]
    beta=(z[:,0]-x[:,0])/(y[:,0]-x[:,0])
    target=p/(R*t)
    if mode=='split':
        salt=(1-beta)*x[:,2]-z[:,2]
        residual=np.c_[(pl-target)/target,(pg-target)/target,salt*50]
        if jacobian:
            db=-((1-beta[:,None])*dx[:,0]+beta[:,None]*dy[:,0])/(y[:,0]-x[:,0])[:,None]
            J=np.stack([cl/target[:,None],cg/target[:,None],50*((1-beta[:,None])*dx[:,2]-x[:,2,None]*db)],axis=1)
    else:
        residual=np.c_[(pl-target)/target,(x[:,0]-z[:,0])*500,(x[:,2]-z[:,2])*50]
        if jacobian:J=np.stack([cl/target[:,None],500*dx[:,0],50*dx[:,2]],axis=1)
    return residual,J if jacobian else None,(beta,x,y,pl*R*t,pg*R*t)
def newton(e,t,p,z,models,tau,mode):
    e=e.copy()
    for it in range(70):
        f,J,_=equations(e,t,p,z,models,tau,mode,True)
        ids=np.flatnonzero(abs(f).max(1)>1e-11)
        if not len(ids):break
        delta=np.einsum('nij,nj->ni',np.linalg.pinv(J[ids],rcond=1e-12),f[ids])
        delta/=np.maximum(1.,abs(delta).max(1)/1.5)[:,None]
        rem=np.arange(len(ids))
        for scale in (.5**np.arange(12)):
            i=ids[rem];trial=e[i].copy();trial[:,1:]-=scale*delta[rem]
            ft,_,_=equations(trial,t[i],p[i],z[i],models,tau,mode,False)
            ok=(ft**2).sum(1)<(f[i]**2).sum(1)
            e[i[ok]]=trial[ok];rem=rem[~ok]
            if not len(rem):break
        if len(rem)==len(ids):break
    f,_,props=equations(e,t,p,z,models,tau,mode,False)
    return e,f,props
def run(models,tau,folder,split='test',limit=None,bracket=False,seed=None,side=False):
    base=POOL/'brine_data_expanded'
    ties=npz(base/'train_ties.npz');tl=npz(base/'train_liquid.npz');tv=npz(base/'train_gas.npz')
    def coords(t,p,m):return np.c_[1000/t,np.log(p/1e7),np.log(m)]
    interp=RBFInterpolator(coords(ties['T'],ties['P'],ties['m']),ties['eta'][:,1:],neighbors=32,kernel='thin_plate_spline',smoothing=1e-9)
    if seed is None:
        inputs=npz(base/f'{split}_ties.npz');liquid=npz(base/f'{split}_liquid.npz');gas=npz(base/f'{split}_gas.npz')
    else:
        from native_brine import pair
        u=np.random.default_rng(seed).random((512,3))
        t=295+128*u[:,0];p=1e6*45**u[:,1];m=.05+4.95*u[:,2]
        l,g=pair(t,p,m)
        if len(l.phi)!=len(t):raise ValueError('A sampled brine reference was lost')
        inputs={'T':t,'P':p};liquid={'x':l.q[:,1:]/l.q[:,1:].sum(1)[:,None]}
        gas={'x':g.q[:,1:3]/g.q[:,1:].sum(1)[:,None]}
    n=len(inputs['T']) if limit is None else limit
    fr=np.array([-1e-5,1e-5,.01,.1,.5,.99,.99999] if side else [1e-5,.01,.1,.5,.9,.99,.99999])
    Z=((1-fr[None,:,None])*liquid['x'][:n,None,:]+fr[None,:,None]*np.pad(gas['x'][:n],((0,0),(0,1)))[:,None,:]).reshape(-1,3)
    T=inputs['T'][:n].repeat(7);P=inputs['P'][:n].repeat(7)
    # Estimate salinity using only the feed and the gaseous water concentration
    # from offline training. Model branches supply every final pressure and density.
    water=Z[:,1].copy();center=coords(ties['T'],ties['P'],ties['m'])
    for _ in range(3):
        mest=np.clip(Z[:,2]/(.018015268*np.maximum(water,1e-12)),.03,7.)
        ix=cKDTree(center).query(coords(T,P,mest))[1]
        frac=np.clip((Z[:,0]-tl['x'][ix,0])/(tv['x'][ix,0]-tl['x'][ix,0]),0,1)
        water=Z[:,1]-frac*tv['x'][ix,1]
    start=np.c_[-1/(R*T),interp(coords(T,P,mest))]
    rows=[]
    for block in range(0,len(P),64):
        i=np.arange(block,min(block+64,len(P)));t,p,z=T[i],P[i],Z[i]
        e,f,props=newton(start[i],t,p,z,models,tau,'split')
        beta,x,y,pl,pg=props
        cerr=abs((1-beta[:,None])*x+beta[:,None]*y-z).max(1)
        perr=np.maximum(abs(pl-p),abs(pg-p))
        accepted=(cerr<1e-9)&(perr<.01)&(beta>0)&(beta<1)
        if bracket and not accepted.all():
            from brine_bracket import trace
            ix=np.flatnonzero(~accepted)
            ok,ee,bb,xxx,yyy=trace(models,tau,t[ix],p[ix],z[ix],start[i[ix]])
            pp=[fields(model,ee,tt)[0]*R*t[ix] for model,tt in zip(models,tau)]
            pe=np.maximum(abs(pp[0]-p[ix]),abs(pp[1]-p[ix]))
            ce=abs((1-bb[:,None])*xxx+bb[:,None]*yyy-z[ix]).max(1)
            use=ok&(ce<1e-9)&(pe<.01)&(bb>0)&(bb<1)
            changed=ix[use];e[changed]=ee[use];beta[changed]=bb[use];x[changed]=xxx[use];y[changed]=yyy[use]
            accepted[changed]=True;perr[changed]=pe[use];cerr[changed]=ce[use]
        label=np.where(accepted,'two','unresolved')
        for ix in np.array_split(np.flatnonzero(~accepted),1):
            if not len(ix):continue
            ep,_,(b,xx,yy,pll,pgg)=newton(e[ix],t[ix],p[ix],z[ix],models,tau,'liquid')
            cc=abs(xx-z[ix]).max(1); pp=np.maximum(abs(pll-p[ix]),np.maximum(pgg-p[ix],0))
            good=(cc<1e-9)&(pp<.01)
            fixed=ix[good];label[fixed]='liquid';beta[fixed]=0.;x[fixed]=xx[good];y[fixed]=yy[good]
            cerr[fixed]=cc[good];perr[fixed]=pp[good];e[fixed]=ep[good]
        for j,k in enumerate(i):
            expected='liquid' if fr[k%7]<0 else 'two'
            rows.append(dict(mother=int(k//7),T=t[j],P_Pa=p[j],reference_beta=max(0.,fr[k%7]),reference_label=expected,
                predicted_label=label[j],predicted_beta=beta[j],phase_match=bool(label[j]==expected),residual_composition=cerr[j],
                residual_pressure_Pa=perr[j],z_H2=z[j,0],z_water=z[j,1],z_salt=z[j,2],liquid_H2=x[j,0],gas_water=y[j,1],
                reference_liquid_H2=liquid['x'][k//7,0],reference_gas_water=gas['x'][k//7,1],
                eta_H2=e[j,1],eta_water=e[j,2],eta_salt=e[j,3]))
    frame=pd.DataFrame(rows);frame.to_csv(folder/'pointwise.csv',index=False)
    result=dict(rows=len(frame),matches=int(frame.phase_match.sum()),labels={str(k):int(v) for k,v in frame.predicted_label.value_counts().items()},
        two_phase_beta_MAE_closed=float(abs(frame.predicted_beta-frame.reference_beta)[frame.phase_match & frame.reference_label.eq('two')].mean()))
    dump(folder/'result.json',result);print(result,flush=True)

from scipy.spatial import cKDTree
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--run',default='runs');a.add_argument('--name',default='confirmation')
    a.add_argument('--split',default='test');a.add_argument('--limit',type=int)
    a.add_argument('--bracket',action='store_true');a.add_argument('--seed',type=int);a.add_argument('--side',action='store_true')
    args=a.parse_args();threadpool_limits(1);md=ROOT/args.run/'brine';out=md/args.name;out.mkdir(exist_ok=False)
    run(*load_model(md),out,args.split,args.limit,args.bracket,args.seed,args.side)
