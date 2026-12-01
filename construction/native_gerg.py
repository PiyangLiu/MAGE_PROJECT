"""Isothermal pressure response of native GERG tangent planes."""
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import ConvexHull
from scipy.sparse import coo_matrix
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'reference_gerg'/'programs'))
from gerg_standalone_reference import GERGTeacher,R,T,stable_tangent
RT=R*T
PHASES=('liquid','vapor')
def read(path):
    with np.load(path, allow_pickle=False) as d:
        return dict(d)
class Chart:
    def __init__(self, model, phase):
        self.c = model[phase+'_q'][:,1:].copy()
        q = model[phase+'_q']
        self.tau=float(model['tau_'+phase])
        self.offset=float(model['shared_offset'])
        self.b=model[phase+'_phi'] + q[:,0]*(-1/RT-model[phase+'_eta'][:,0]) - (self.c*model[phase+'_eta'][:,1:]).sum(1)
        self.cc=(self.c[:,:,None]*self.c[:,None,:]).reshape(-1,9)

    def at(self, eta, derivatives=True):
        planes=(eta@self.c.T + self.b)/self.tau
        top=planes.max(1)
        ex=np.exp(planes-top[:,None])
        total=ex.sum(1)
        w=ex/total[:,None]
        c=w@self.c
        phi=self.tau*(top+np.log(total/len(self.b)))+self.offset
        H=None
        if derivatives:
            H=((w@self.cc).reshape(-1,3,3)-c[:,:,None]*c[:,None,:])/self.tau
        return phi,c,H,w

def inverse(chart, eta, target, z):
    eta=eta.copy()
    done=np.zeros(len(eta),bool)
    for _ in range(75):
        ids=np.flatnonzero(~done)
        if not len(ids):
            break
        phi,c,H,_=chart.at(eta[ids])
        rho=c.sum(1)
        x=c/rho[:,None]
        jac=np.empty((len(ids),3,3))
        jac[:,0]=c/500.
        jac[:,1:]=(H[:,:2]-x[:,:2,None]*H.sum(1)[:,None,:])/rho[:,None,None]
        residual=np.column_stack(((phi-target[ids])/500.,(x-z[ids])[:,:2]))
        good=(abs(phi-target[ids])<1e-7)&(abs(x-z[ids]).max(1)<1e-9)
        done[ids[good]]=True
        ids=ids[~good]
        if not len(ids):
            continue
        old=(residual[~good]**2).sum(1)
        step=-np.einsum('nij,nj->ni',np.linalg.pinv(jac[~good],rcond=1e-13),residual[~good])
        step/=np.maximum(1.,abs(step).max(1)/.04)[:,None]
        trial=np.arange(len(ids))
        for scale in .5**np.arange(12):
            eta1=eta[ids[trial]]+scale*step[trial]
            pv,cv,_,_=chart.at(eta1,False)
            ev=np.column_stack(((pv-target[ids[trial]])/500.,(cv/cv.sum(1)[:,None]-z[ids[trial]])[:,:2]))
            accepted=(ev**2).sum(1)<old[trial]
            eta[ids[trial[accepted]]]=eta1[accepted]
            trial=trial[~accepted]
            if not len(trial):
                break
        if len(trial)==len(ids):
            break
    return eta,done

def native_variants(model, baseline, shift, grid, cap, teacher):
    out={k:v.copy() for k,v in model.items()}
    cursor=0
    for p in PHASES:
        q=model[p+'_q'];eta=model[p+'_eta']
        size=len(q)
        desired=shift[cursor:cursor+size]
        cursor+=size
        for j in np.flatnonzero(abs(desired)>.02):
            c=q[j,1:]
            old=-1/(R*eta[j,0])
            original=-1/(R*baseline[p+'_eta'][j,0])
            def intercept(state):
                return (state['phi']+state['q'][0]*(-1/RT-state['eta'][0])-state['q'][1:]@state['eta'][1:])*RT
            current={k:model[p+'_'+k][j] for k in ('q','eta','phi')}
            target=intercept(current)+desired[j]
            t=old
            for _ in range(3):
                st,eigen=stable_tangent(teacher,c,t)
                cv=float(teacher.model.internal_energy_tv(t,1.,c,dedt=True)[1])
                slope=cv*T*(1/t-1/T)
                if slope>=-.01:
                    break
                t=np.clip(t+(target-intercept(st))/slope,max(T,original-cap),min(360.,original+cap))
            t=original+grid*round((t-original)/grid)
            if abs(t-old)<grid/2 or not T<=t<=360:
                continue
            st,eigen=stable_tangent(teacher,c,t)
            if eigen>0 and st['phi']>0:
                for k in ('q','eta','phi'):
                    out[p+'_'+k][j]=st[k]
    return out
def molar_energy_derivatives(eos, temperature, concentrations):
    """Evaluate dU/dn at fixed T,V using Thermopack's native component buffer."""
    from ctypes import POINTER, byref, c_double, c_int
    from thermopack.utils import get_contribution_flag

    eos.activate()
    kernel = eos.s_internal_energy_tv
    kernel.argtypes = [POINTER(c_double)] * 7 + [POINTER(c_int)]
    kernel.restype = None
    count = len(concentrations)
    amounts = (c_double * count)(*concentrations)
    derivative = (c_double * count)()
    contribution = get_contribution_flag('IR')
    kernel(byref(c_double(temperature)), byref(c_double(1.)), amounts,
           byref(c_double()), None, None, derivative, contribution)
    return np.array(derivative)

def derivatives(model,teacher):
    result=[]
    for ph in PHASES:
        q=model[ph+'_q'];eta=model[ph+'_eta'];temps=-1/(R*eta[:,0])
        # derivative of the pressure-plane intercept wrt its chemical slope,
        # including the thermal-coordinate term when T_support differs from T.
        de=np.array([molar_energy_derivatives(teacher.model,t,c) for t,c in zip(temps,q[:,1:])])
        result.append(eta[:,1:]-(-1/RT-eta[:,0,None])*de)
    return result

def subset(d,i):return {k:v[i] for k,v in d.items() if v.ndim and len(v)==len(d['phi'])}

def native(model,change,teacher,slopes):
    n=sum(len(model[p+'_phi']) for p in PHASES)
    curr={k:v.copy() for k,v in model.items()}
    if slopes:
        delta=change[n:].reshape(3,n).T;pos=0
        for ph in PHASES:
            for j,(eta,q) in enumerate(zip(model[ph+'_eta'],model[ph+'_q'])):
                cc=q[1:]*np.exp(.002*delta[pos+j]);t=-1/(R*eta[0])
                st,eig=stable_tangent(teacher,cc,t)
                if eig<=0 or st['phi']<=0:continue
                for col in ('phi','q','eta'):curr[ph+'_'+col][j]=st[col]
            pos+=len(model[ph+'_phi'])
    return native_variants(curr,curr,change[:n],.001,3.,teacher)

def concat(ds,keys):return {k:np.concatenate([d[k] for d in ds]) for k in keys}
def dynamic_system(model,d,teacher,slopes,warm=None,calc=True):
    charts=[Chart(model,p) for p in PHASES];width=[len(ch.b) for ch in charts];n=sum(width)
    deriv=derivatives(model,teacher) if slopes and calc else None
    start=d['eta'][:,1:].copy() if warm is None else warm.copy()
    gap=np.full(len(start),np.nan);sens=np.full(len(start),np.nan)
    rr=[];cc=[];vv=[]
    for k,own in enumerate(charts):
        other=charts[1-k];cand=np.flatnonzero(d['active']==k)
        hull=ConvexHull(own.c[:,:2]/own.c.sum(1)[:,None]).equations
        z=d['overall_composition'][cand,:2];inside=(z@hull[:,:2].T+hull[:,2]).max(1)<-1e-11;cand=cand[inside]
        for begin in range(0,len(cand),96):
            i=cand[begin:begin+96];p=d['phi'][i];z=d['overall_composition'][i]
            e,ok=inverse(own,start[i],p,z)
            # Unresolved charts are tracked and excluded individually.
            i=i[ok];e=e[ok];p=p[ok]
            if not len(i):continue
            start[i]=e
            pa,ca,h,wa=own.at(e);pb,cb,_,wb=other.at(e,False)
            rho=ca.sum(1);x=ca/rho[:,None]
            J=np.concatenate([ca[:,None],(h[:,:2]-x[:,:2,None]*h.sum(1)[:,None,:])/rho[:,None,None]],axis=1)
            adj=np.einsum('nij,nj->ni',np.linalg.pinv(J.transpose(0,2,1),rcond=1e-13),cb)
            gap[i]=(pb-p)*RT;sens[i]=adj[:,0]-1
            if not calc:continue
            u=np.c_[adj[:,1:],np.zeros(len(i))]-(adj[:,1:]*x[:,:2]).sum(1)[:,None]
            aa=-wa*(adj[:,0,None]+(u@own.c.T-(u*ca).sum(1)[:,None])/(rho[:,None]*own.tau))
            for branch,grad in ((k,aa),(1-k,wb)):
                ii,j=np.nonzero(abs(grad)>2e-6);col=j+(width[0] if branch else 0)
                rr.append(i[ii]);cc.append(col);vv.append(grad[ii,j])
                if slopes:
                    for axis in range(3):
                        dc=charts[branch].c[j,axis]*.002
                        v=grad[ii,j]*(e[ii,axis]-deriv[branch][j,axis])*dc
                        if branch==k:v-=wa[ii,j]*u[ii,axis]*dc/rho[ii]
                        rr.append(i[ii]);cc.append((axis+1)*n+col);vv.append(v*RT)
    J=None if not calc else coo_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(len(start),(4 if slopes else 1)*n)).tocsr()
    return gap,sens,J,start
