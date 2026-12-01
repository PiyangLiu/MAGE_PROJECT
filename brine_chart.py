"""Implicit bubble/dew composition sensitivity at fixed T,P and liquid salt molality."""
import numpy as np
from scipy.sparse import csr_matrix,hstack,vstack
from selector import fields
MW=.018015268

def values(e,models,tau,offset,target,sr,jac):
    props=[]
    for model,t in zip(models,tau):
        p,q,w=fields(model,e,t,True);c=q[:,1:];rho=c.sum(1);x=c/rho[:,None]
        H=np.zeros((len(e),3,3))
        if jac:
            for j in range(3):
                H[:,:,j]=(w*(model.q[None,:,j+1]-c[:,j,None]))@model.q[:,1:]/t
        props.append((p+offset,c,x,w,H))
    pl,cl,_,_,hl=props[0];pg,cg,_,_,hg=props[1]
    err=np.c_[(pl-target)/target,(pg-target)/target,np.log(cl[:,2]/cl[:,1]/sr)]
    J=np.stack([cl/target[:,None],cg/target[:,None],hl[:,2]/cl[:,2,None]-hl[:,1]/cl[:,1,None]],1)
    return err,J,props

def inverse(e,models,tau,offset,target,sr):
    from scipy.optimize import least_squares
    original=e.copy();e=e.copy()
    for _ in range(42):
        f,J,_=values(e,models,tau,offset,target,sr,True)
        ids=np.flatnonzero(abs(f).max(1)>5e-10)
        if not len(ids):break
        dx=np.einsum('nij,nj->ni',np.linalg.pinv(J[ids]),f[ids])
        dx/=np.maximum(1,abs(dx).max(1)/3)[:,None]
        rem=np.arange(len(ids))
        for rate in .5**np.arange(13):
            i=ids[rem];trial=e[i].copy();trial[:,1:]-=rate*dx[rem]
            ft=values(trial,models,tau,offset,target[i],sr[i],False)[0]
            good=(ft**2).sum(1)<(f[i]**2).sum(1)
            e[i[good]]=trial[good];rem=rem[~good]
            if not len(rem):break
        if len(rem)==len(ids):break
    bad=abs(values(e,models,tau,offset,target,sr,False)[0]).max(1)>1e-8
    for i in np.flatnonzero(bad):
        def fg(v):
            q=np.r_[original[i,0],v][None]
            f,J,_=values(q,models,tau,offset,target[i:i+1],sr[i:i+1],True)
            return f[0],J[0]
        best=np.linalg.norm(fg(e[i,1:])[0])
        for seed in [original[i,1:],e[i,1:],original[i,1:]+[0,0,-5],original[i,1:]+[0,0,5]]:
            sol=least_squares(lambda v:fg(v)[0],seed,jac=lambda v:fg(v)[1],x_scale='jac',
                              ftol=1e-14,gtol=1e-14,xtol=1e-14,max_nfev=300)
            error=np.linalg.norm(sol.fun)
            if error<best:e[i,1:]=sol.x;best=error
            if best<1e-8:break
    return e
def endpoint_response(ref,models,tau,offset,derivs,keep_J):
    residual=[];matrices=[];rhs=[]
    for begin in range(0,len(ref[0].phi),64):
        s=slice(begin,begin+64);target=ref[0].phi[s]
        sr=ref[0].q[s,3]/ref[0].q[s,2]
        e=inverse(ref[0].eta[s],models,tau,offset,target,sr)
        f,J,props=values(e,models,tau,offset,target,sr,True)
        unresolved=abs(f).max(1)>1e-7
        if unresolved.any():
            # Discarding a hard inverse would make the calibration score optimistic.
            raise ValueError(f'Unresolved fixed-molality inverses: {unresolved.sum()} / {len(e)}, max {abs(f).max():g}')
        invJ=np.linalg.pinv(J);rr=[];blocks=[]
        for k,idx in [(0,0),(1,1)]:
            p,c,x,w,H=props[k];r=ref[k].q[s,1:];xr=r/r.sum(1)[:,None]
            scale=(np.full(len(x),2.e-6) if k==0 else .00003+.001*xr[:,idx])
            rr.append((x[:,idx]-xr[:,idx])/scale)
            if not keep_J:continue
            rho=c.sum(1)
            xprime=(H[:,idx]-x[:,idx,None]*H.sum(1))/rho[:,None]
            adj=np.einsum('ni,nij->nj',xprime,invJ)
            cols=[]
            for h,(lib,t) in enumerate(zip(models,tau)):
                _,ch,xh,wh,Hh=props[h];slope=lib.q[:,1:]
                for dq,db in derivs[h]:
                    dL=e@dq.T+db
                    dP=wh*dL
                    def dc(j):
                        return wh*(dq[None,:,j+1]+dL/t*(slope[None,:,j]-ch[:,j,None]))
                    val=-adj[:,h,None]*dP/target[:,None]
                    if h==0:
                        val-=adj[:,2,None]*(dc(2)/ch[:,2,None]-dc(1)/ch[:,1,None])
                    if h==k:
                        dtotal=wh*(dq[:,1:].sum(1)[None,:]+dL/t*(slope.sum(1)[None,:]-rho[:,None]))
                        val+=(dc(idx)-x[:,idx,None]*dtotal)/rho[:,None]
                    cols.append(csr_matrix(np.where(wh>1e-8,val/scale[:,None],0.)))
            cols.append(csr_matrix((-(adj[:,0]+adj[:,1])/target/scale)[:,None]))
            blocks.append(hstack(cols,format='csr'))
        residual.append(np.stack(rr,1))
        vector=np.concatenate(rr);robust=1/np.sqrt(np.maximum(1,abs(vector)/8))
        if keep_J:
            matrices.append(vstack(blocks).multiply(robust[:,None]).tocsr());rhs.append(-vector*robust)
    return np.concatenate(residual),(vstack(matrices).tocsr(),np.concatenate(rhs)) if keep_J else None
