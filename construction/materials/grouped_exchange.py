"""Spatially regularized native exchange. Shared spline coefficients enforce smooth repairs."""
import argparse,hashlib
import numpy as np
from scipy.interpolate import BSpline
from scipy.sparse import csr_matrix,block_diag,hstack,vstack
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from native_exchange import examples,generate,parameters,perturb
from brine_chart import endpoint_response
from selector import ROOT,Library,dump
from cases import npz

def spline(x,n):
    normalized=(x-x.min())/max(x.max()-x.min(),1e-12)
    degree=min(3,n-1)
    knots=np.r_[np.zeros(degree),np.linspace(0,1,n-degree+1),np.ones(degree)]
    return BSpline.design_matrix(np.clip(normalized,0,1),knots,degree).toarray()
def tensor(v,nodes):
    B=np.ones((len(v),1))
    for x,n in nodes:B=(B[:,:,None]*spline(x,n)[:,None,:]).reshape(len(x),-1)
    return csr_matrix(np.where(B>1e-9,B,0.))
def main():
    a=argparse.ArgumentParser();a.add_argument('--base',default='moment');a.add_argument('--out',default='spline')
    a.add_argument('--rounds',type=int,default=28);a.add_argument('--train',type=int,default=2048)
    a.add_argument('--margin',action='store_true')
    a.add_argument('--tail',action='store_true')
    a.add_argument('--edge',action='store_true')
    a.add_argument('--pressure',action='store_true')
    a.add_argument('--levels',action='store_true')
    a.add_argument('--faces',action='store_true',help='Add independent strata on temperature and salinity faces')
    args=a.parse_args();threadpool_limits(2)
    out=ROOT/args.out/'brine';out.mkdir(parents=True,exist_ok=False)
    a=npz(ROOT/args.base/'brine/supports.npz');tt=a['tau'];off=float(a['shared_offset'])
    libs=[Library(a[f'eta{k}'],a[f'phi{k}'],a[f'q{k}'],[]) for k in (0,1)]
    vs=[parameters('brine',m,k) for k,m in enumerate(libs)]
    kernels=[]
    for k,(v,m) in enumerate(zip(vs,libs)):
        if k==0:
            levels=np.unique(np.round(m.q[:,1],6))
            coord=np.searchsorted(levels,np.round(m.q[:,1],6)) if len(levels)<20 else np.log1p(m.q[:,1])
            B=tensor(v,[(v[:,0],8 if args.edge else 7 if args.tail else 6 if args.margin else 5),(np.exp(v[:,3] if args.tail else v[:,3]/2),12 if args.edge else 10 if args.tail else 7 if args.margin else 4),(coord,min(11 if args.edge else 9,len(levels)))])
            if args.levels:
                original=npz(ROOT/'moment/brine/supports.npz')
                quantum=np.round(original['q0'][:,1],6)
                levels,group=np.unique(quantum,return_inverse=True)
                vp=parameters('brine',Library(original['eta0'],original['phi0'],original['q0'],[]),0)
                surf=tensor(v,[(vp[:,0],8),(np.exp(vp[:,3]),9)]).toarray()
                B=csr_matrix((surf[:,:,None]*(group[:,None]==np.arange(len(levels)))[:,None,:]).reshape(len(v),-1))
        else:B=tensor(v,[(v[:,0],4),(v[:,1],5),(v[:,2],4)])
        kernels.extend([B]*v.shape[1])
    kernels.append(csr_matrix([[1.]]));M=block_diag(kernels,format='csr')
    scales=[np.array([1.,.075,.18,.08]),np.array([.8,.05,.06])]
    train=examples('brine',args.train,316791);tune=examples('brine',512,316792)
    if args.margin:
        from scipy.stats import qmc
        from native_brine import pair
        def pool(n,seed):
            u=qmc.Sobol(3,scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(n))))[:n]
            m=.05+4.95*u[:,2]
            m[::4]=.05+4.95*(.5-.5*np.cos(np.pi*u[::4,2]))
            t=295+128*u[:,0];p=1e6*45**u[:,1]
            if args.edge:
                # High-P, high-molality stratum and independent edge probes.
                p[1::3]=1e6*(22+24*u[1::3,1]);m[1::3]=3.5+1.55*u[1::3,2]
                p[2::6]=1e6*(.95+44.3*u[2::6,1]);m[2::6]=4.65+.4*u[2::6,2]
            if args.pressure:
                p[::3]=1e6*(37+9*u[::3,1]);m[::3]=.045+5.0*u[::3,2]
                t[::9]=290+140*(.5-.5*np.cos(np.pi*u[::9,0]))
            if args.levels:
                # The full experimental measure, plus a separate stratum for
                # both boundaries of the high-pressure isotherms.
                m=.05+4.95*u[:,2];t=295+128*u[:,0];p=1e6*45**u[:,1]
                p[1::3]=1e6*(21+24*u[1::3,1])
                m[1::6]=3.25+1.75*u[1::6,2]
                p[2::6]=1e6*(39+6*u[2::6,1])
                m[2::6]=.05+4.95*(.5-.5*np.cos(np.pi*u[2::6,2]))
            if args.faces:
                # Resolve dilute and concentrated corners at both temperature extremes.
                # Entire pressure span is retained in these strata.
                t[::4]=294+130*(.5-.5*np.cos(np.pi*u[::4,0]))
                m[::4]=.045+4.96*(.5-.5*np.cos(np.pi*u[::4,2]))
                t[3::4]=295+128*(.5-.5*np.cos(np.pi*u[3::4,0]))
                m[3::4]=.05*100**u[3::4,2]
                p[3::4]=1e6*(1+44*u[3::4,1])
            return pair(t,p,m)
        train=pool(args.train,917138 if args.pressure else 916538 if args.edge else 913538 if args.tail else 913536);tune=pool(2048 if args.pressure else 1536 if args.edge else 1024,917139 if args.pressure else 916539 if args.edge else 913539 if args.tail else 913537)
        if args.faces:
            train=pool(args.train,935764)
            tune=pool(2048,935765)
    def merit_value(v):
        if args.margin:
            h=abs(v[:,0])
            if args.tail:return np.mean(np.maximum(h-2.,0)**2)**.5+.10*np.mean(h)+.004*np.mean(abs(v[:,1]))
            return np.mean(h)+.9*np.quantile(h,.985)+.35*np.max(h)+.018*np.mean(abs(v[:,1]))
        return np.mean(abs(v))+.08*np.quantile(abs(v),.95)
    hist=[];best=np.inf
    for it in range(args.rounds+1):
        mods=[generate('brine',k,v) for k,v in enumerate(vs)]
        deriv=[]
        for k,(v,ss) in enumerate(zip(vs,scales)):
            dd=[]
            for j,sc in enumerate(ss):
                eps=1e-4
                hi=generate('brine',k,perturb(v,j,eps*sc,'brine'))
                lo=generate('brine',k,perturb(v,j,-eps*sc,'brine'))
                dd.append(((hi.q-lo.q)/(2*eps),((hi.phi-(hi.q*hi.eta).sum(1))-(lo.phi-(lo.q*lo.eta).sum(1)))/(2*eps)))
            deriv.append(dd)
        vv,_=endpoint_response(tune,mods,tt,off,[],False)
        merit=merit_value(vv)
        print(it,merit,'H2 MAE',np.mean(abs(vv[:,0]))*2e-6,flush=True)
        hist.append(dict(it=it,score=merit,solute_MAE=float(np.mean(abs(vv[:,0]))*2e-6),solute_max=float(max(abs(vv[:,0]))*2e-6)))
        if merit<best:
            best=merit;archive=dict(tau=tt,shared_offset=off)
            for k,m in enumerate(mods):
                for nm in ('phi','q','eta'):archive[nm+str(k)]=getattr(m,nm)
            np.savez_compressed(out/'supports.npz',**archive)
        dump(out/'selection.json',dict(history=hist,best=best,model_sha256=hashlib.sha256((out/'supports.npz').read_bytes()).hexdigest()))
        if it==args.rounds:break
        residual,(J,rhs)=endpoint_response(train,mods,tt,off,deriv,True)
        if args.margin:
            weights=[]
            for s in range(0,len(residual),64):
                block=residual[s:s+64]
                # Undo Huber downweighting of endangered bubble margins, then
                # enforce both signs. No class is favored.
                risk=np.sqrt(np.maximum(1,abs(block[:,0])/8))*np.clip(abs(block[:,0])/2.5,.7,4)
                if args.tail:risk=np.sqrt(np.maximum(1,abs(block[:,0])/8))*np.clip(abs(block[:,0])/2,.5,2.5)
                if args.levels:risk=np.sqrt(np.maximum(1,abs(block[:,0])/8))*np.clip(abs(block[:,0])/1.25,.35,4)
                weights.extend([risk,np.full(len(block),.04 if args.tail else .13)])
            weights=np.concatenate(weights)
            J=J.multiply(weights[:,None]).tocsr();rhs=rhs*weights
        B=(J@M).tocsr()
        norms=np.maximum(np.asarray(B.power(2).sum(0)).ravel()**.5,.05)
        A=B.multiply(1/norms).tocsr();At=A.T.tocsr()
        def fg(x):
            y=A@x-rhs
            return .5*(y@y)+.00015*(x@x),At@y+.0003*x
        opt=minimize(fg,np.zeros(len(norms)),jac=True,method='L-BFGS-B',
                     bounds=list(zip(-norms,norms)),options={'maxiter':200,'maxcor':12,'ftol':1e-10})
        step=M@(opt.x/norms);cursor=0;dvs=[]
        for k,(v,ss) in enumerate(zip(vs,scales)):
            dx=np.column_stack([step[cursor+j*len(v):cursor+(j+1)*len(v)]*sc for j,sc in enumerate(ss)])
            cursor+=v.size;dvs.append(dx)
        for rate in [1.,.5,.25,.125,.0625,.03125]:
            cand=[v+rate*dx for v,dx in zip(vs,dvs)]
            cand[0][:,3]=np.clip(cand[0][:,3],-22,np.log(5.55))
            om=off+rate*step[-1]
            mm=[generate('brine',k,v) for k,v in enumerate(cand)]
            v2,_=endpoint_response(tune,mm,tt,om,[],False)
            if merit_value(v2)<merit:
                vs,off=cand,om;break
        else:break
if __name__=='__main__':main()
