"""Joint two-branch native support exchange by linearized pressure and endpoint composition."""
import argparse,hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix,hstack,vstack,eye
from scipy.sparse.linalg import lsqr
from scipy.stats import qmc
from threadpoolctl import threadpool_limits
from selector import ROOT,Library,fields,dump,R
from native_pr import ties,state
from native_brine import pair,native,MW
from cases import npz

def parameters(name,model,k):
    t=-1/(R*model.eta[:,0])
    p=model.phi*R*t;c=model.q[:,1:];x=c/c.sum(1)[:,None]
    if name=='noniso':return np.c_[t,np.log(p),x[:,0]]
    if k==0:return np.c_[t,np.log(p),np.log(x[:,0]/(MW*x[:,1])),np.log(x[:,2]/(MW*x[:,1]))]
    return np.c_[t,np.log(p),np.log(x[:,1]/x[:,0])]
def generate(name,k,v):
    t,p=v[:,0],np.exp(v[:,1])
    if name=='noniso':return state(t,p,v[:,2],bool(k),True)[1]
    if k==0:return native(t,p,np.exp(v[:,3]),np.exp(v[:,2]),np.full(len(v),.01),False)
    y=1/(1+np.exp(-v[:,2]))
    return native(t,p,np.ones(len(y)),np.full(len(y),.03),y,True)
def perturb(v,j,step,name):
    tmp=v.copy();tmp[:,j]+=step
    if name=='noniso':tmp[:,2]=np.clip(tmp[:,2],1e-8,1-1e-8)
    return tmp
def examples(name,n,seed):
    u=qmc.Sobol(3,scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(n))))[:n]
    if name=='noniso':l,g=ties(295+55*u[:,0],1e6+6e6*u[:,1],True)
    else:l,g=pair(295+128*u[:,0],1e6*45**u[:,1],.05*100**u[:,2])
    return l,g
def response(name,ref,models,tau,offset,derivs,keep_J):
    if name=='brine_endpoint':
        from brine_chart import endpoint_response
        return endpoint_response(ref,models,tau,offset,derivs,keep_J)
    n=len(ref[0].phi)
    rows=[];rhs=[];metrics=[]
    for start in range(0,n,64):
        s=slice(start,start+64)
        e=ref[0].eta[s];result=[]; blocks=[]
        # Six target observables share the dual coordinates and pressure gauge.
        for k,(model,teacher,t) in enumerate(zip(models,ref,tau)):
            pp,q,w=fields(model,e,t,True);c=q[:,1:];rho=c.sum(1);x=c/rho[:,None]
            cc=teacher.q[s,1:];xt=cc/cc.sum(1)[:,None]
            xid=0 if name=='noniso' or k==0 else 1
            # A trace dissolved fraction and a dilute vapor-water fraction
            # require absolute and relative resolution respectively.
            sx=(np.full(len(pp),1e-4) if name=='noniso' else
                np.full(len(pp),5e-6) if k==0 else .0001+.002*xt[:,xid])
            sp=(np.full(len(pp),.10) if name=='noniso' else np.maximum(teacher.phi[s]*.0001,.06))
            row=[(pp+offset-teacher.phi[s])/sp,(x[:,xid]-xt[:,xid])/sx]
            if name=='brine' and k==0:
                ss=np.maximum(.01*xt[:,2],.00005);row.append((x[:,2]-xt[:,2])/ss)
            result.append(row)
            if not keep_J:continue
            cols=[[] for _ in row]
            for dq,db in derivs[k]:
                dplane=e@dq.T+db
                wp=w*dplane
                cols[0].append(csr_matrix(np.where(w>2e-7,wp/sp[:,None],0.)))
                for channel,idx,scale in [(1,xid,sx)]+([(2,2,ss)] if len(row)==3 else []):
                    cc0=model.q[:,idx+1][None,:]-x[:,idx,None]*model.q[:,1:].sum(1)
                    dr=dq[None,:,idx+1]-x[:,idx,None]*dq[:,1:].sum(1)
                    jac=(wp*cc0/t+w*dr)/(rho*scale)[:,None]
                    cols[channel].append(csr_matrix(np.where(w>2e-7,jac,0.)))
            blocks.append([hstack(ch,format='csr') for ch in cols])
        vals=np.concatenate(result[0]+result[1])
        # Huber weights temper outlying curvature around isolated phase roots.
        robust=1/np.sqrt(np.maximum(abs(vals)/4.,1.))
        rhs.append(-vals*robust)
        metrics.append(np.stack(result[0]+result[1],1))
        if keep_J:
            nw=[b[0].shape[1] for b in blocks]
            B=[]
            for k,channels in enumerate(blocks):
                for j,block in enumerate(channels):
                    left=csr_matrix((block.shape[0],nw[1-k]))
                    col=(np.ones(len(e))/sp if j==0 else np.zeros(len(e)))[:,None]
                    B.append(hstack(([block,left] if k==0 else [left,block])+[csr_matrix(col)]))
            rows.append(vstack(B).multiply(robust[:,None]).tocsr())
    return np.concatenate(metrics), (vstack(rows).tocsr(),np.concatenate(rhs)) if keep_J else None
def main():
    p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--base',required=True);p.add_argument('--out',required=True)
    p.add_argument('--train',type=int,default=3072);p.add_argument('--rounds',type=int,default=12)
    p.add_argument('--endpoint',action='store_true')
    p.add_argument('--bounded',action='store_true')
    p.add_argument('--liquid-solute',action='store_true')
    args=p.parse_args();name=args.case;threadpool_limits(2)
    objective=name+'_endpoint' if args.endpoint else name
    out=ROOT/args.out/name;out.mkdir(parents=True,exist_ok=False)
    a=npz(ROOT/args.base/name/'supports.npz');tau=a['tau'];offset=float(a.get('shared_offset',0))
    raw=[Library(a[f'eta{k}'],a[f'phi{k}'],a[f'q{k}'],np.ones(len(a[f'phi{k}']),bool)) for k in (0,1)]
    base=[parameters(name,m,k) for k,m in enumerate(raw)]
    vs=[v.copy() for v in base]
    train=examples(name,args.train,839103);tune=examples(name,512,839104)
    shifts=([np.array([.6,.012,.002])]*2 if name=='noniso' else [np.array([.6,.018,.06,.05]),np.array([.6,.018,.04])])
    hist=[];best=np.inf
    for it in range(args.rounds+1):
        models=[generate(name,k,v) for k,v in enumerate(vs)]
        derivs=[]
        for k,(v,m,scales) in enumerate(zip(vs,models,shifts)):
            der=[]
            for j,scale in enumerate(scales):
                eps=.0001
                hi=generate(name,k,perturb(v,j,eps*scale,name));lo=generate(name,k,perturb(v,j,-eps*scale,name))
                dq=(hi.q-lo.q)/(2*eps)
                bh=hi.phi-(hi.eta*hi.q).sum(1);bl=lo.phi-(lo.eta*lo.q).sum(1)
                der.append((dq,(bh-bl)/(2*eps)))
            derivs.append(der)
        val,_=response(objective,tune,models,tau,offset,derivs,False)
        score=float(np.mean(abs(val))+.15*np.quantile(abs(val),.95))
        hist.append(dict(iteration=it,score=score,normalized_MAE=np.abs(val).mean(0).tolist(),shared_offset=offset))
        print(name,it,round(score,4),hist[-1]['normalized_MAE'],flush=True)
        if score<best:
            best=score;archive={'tau':tau,'shared_offset':offset}
            for k,m in enumerate(models):
                for key in ('eta','phi','q'):archive[key+str(k)]=getattr(m,key)
            np.savez_compressed(out/'supports.npz',**archive)
        dump(out/'selection.json',{'trace':hist,'best':best,'model_sha256':hashlib.sha256((out/'supports.npz').read_bytes()).hexdigest()})
        if it==args.rounds:break
        residual,(J,rr)=response(objective,train,models,tau,offset,derivs,True)
        norm=np.asarray(J.power(2).sum(0)).ravel()**.5
        damp=.3
        norms=np.maximum(norm,2.)
        A=J.multiply(1/norms).tocsr()
        if args.bounded:
            from scipy.optimize import minimize
            bound=np.full(J.shape[1],2.5)
            if args.liquid_solute:
                bound[:]=0.
                n=len(vs[0]);bound[2*n:3*n]=6.
            bound[-1]=0. if args.liquid_solute else 4.
            use=bound>0
            A=A[:,use];At=A.T.tocsr()
            def fun(v):
                residual=A@v-rr
                return .5*(residual@residual)+.003*(v@v),At@residual+.006*v
            b=norms[use]*bound[use]
            opt=minimize(fun,np.zeros(len(b)),jac=True,bounds=list(zip(-b,b)),method='L-BFGS-B',
                         options=dict(maxiter=200,maxcor=12,ftol=1e-11))
            step=np.zeros(len(bound));step[use]=opt.x/norms[use]
        else:
            step=lsqr(A,rr,damp=damp,iter_lim=100,atol=1e-6,btol=1e-6)[0]/norms
        cursor=0;newvs=[]
        for k,(v,scales) in enumerate(zip(vs,shifts)):
            change=np.empty_like(v)
            for j,scale in enumerate(scales):
                dj=step[cursor:cursor+len(v)];cursor+=len(v)
                change[:,j]=(dj if args.bounded else np.clip(dj,-2.5,2.5))*scale
            newvs.append(change)
        previous=np.mean(np.minimum(abs(val),20))
        for rate in [1.,.5,.25,.125,.0625]:
            trial=[v+rate*dx for v,dx in zip(vs,newvs)]
            for k,v in enumerate(trial):
                v[:,0]=np.clip(v[:,0],287,432)
                if name=='noniso':v[:,2]=np.clip(v[:,2],1e-7,1-1e-7)
                if name=='brine' and k==0:v[:,3]=np.clip(v[:,3],-19,np.log(5.55))
            off=offset+rate*np.clip(step[-1],-5,5)
            mm=[generate(name,k,v) for k,v in enumerate(trial)]
            value,_=response(objective,tune,mm,tau,off,[],False)
            if np.mean(np.minimum(abs(value),20))<previous:
                vs,offset=trial,off;break
        else:break
if __name__=='__main__':main()
