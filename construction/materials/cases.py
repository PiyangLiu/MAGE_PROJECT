from pathlib import Path
import os, sys
import numpy as np
from scipy.optimize import brentq
from selector import Library,Calibration,R,ROOT

CODE=Path(__file__).resolve().parents[2]/'reference_repository/code'
POOL=CODE/'flow_inputs/input_pools'
sys.path.insert(0,str(CODE/'common'))
from mage_core import PREOS,pr_massieu_from_c,RegularHelmholtzLLE
PHASES=('liquid','vapor')
def npz(p):
    with np.load(p,allow_pickle=False) as f:return dict(f)

def subcal(c,i):
    return Calibration(c.eta[i],c.phi[i],c.q[i],c.kind,c.components)
def calibration(a,b,idx):
    return Calibration((a.eta[idx]+b.eta[idx])*.5,np.stack([a.phi[idx],b.phi[idx]],1),
                       np.stack([a.q[idx],b.q[idx]],1),'tie',slice(1,None))
def convert(d):
    return Library(d['eta'],d['phi'] if 'phi' in d else d['psi'],d['q'],
                   d.get('is_equilibrium',np.ones(len(d['eta']))).astype(bool))
def joined(a,b):
    return Library(*(np.concatenate([getattr(a,k),getattr(b,k)]) for k in ('eta','phi','q','boundary')))
def pr_ties(temps,pressures):
    eos=PREOS()
    cs=[[],[]]
    for t,p in zip(temps,pressures):
        ref=eos.binary_vle(t,p)
        if not ref['success'] or ref['y'][0]-ref['x'][0]<1e-4:
            raise ArithmeticError(f'PR VLE unresolved {t}, {p}')
        for j,(key,phase) in enumerate(zip(('x','y'),PHASES)):
            cs[j].append(eos.state(t,p,ref[key],phase)['c'])
    return [convert(pr_massieu_from_c(temps,c,eos.names)) for c in cs]
XBIN=brentq(lambda x:np.log(x/(1-x))+3*(1-2*x),.001,.2)
def lle_states(p,x):
    # For the manuscript free energy, p=sum(c_i mu_i)-f=p0+K/2*((c/c0)^2-1).
    c=1e4*np.sqrt(1+2*(p-5e6)/1e9)
    mix=x*np.log(x)+(1-x)*np.log(1-x)+3*x*(1-x)
    deriv=np.log(x/(1-x))+3*(1-2*x)
    common=1e9*(c-1e4)/1e8/(R*300)
    e=np.c_[np.full(len(p),-1/(R*300)),common+mix+(1-x)*deriv,common+mix-x*deriv]
    q=np.c_[.5e9*((c-1e4)/1e4)**2-5e6,c*x,c*(1-x)]
    return Library(e,p/(R*300),q,np.isclose(x,XBIN)|np.isclose(x,1-XBIN))

def setup(name):
    rng=np.random.default_rng(814031)
    if name=='six':
        folder=CODE/'supplementary_note6_sixcomponent/data'
        d=npz(folder/'candidate.npz')
        libs=[Library(d['eta'],d['phi_'+ph],d['q_'+ph],abs(d['perturbation'])<.021) for ph in PHASES]
        v=npz(folder/'validation.npz')
        v=Calibration(v['eta'],np.column_stack([v['phi_'+p] for p in PHASES]),np.stack([v['q_'+p] for p in PHASES],1),'dual',slice(None))
        return libs,subcal(v,slice(None,None,2)),subcal(v,slice(1,None,2))
    if name=='lle':
        p=rng.uniform(4.48e6,5.52e6,1024)
        xx=np.r_[np.full(400,XBIN),rng.uniform(.005,.20,624)]
        libs=[lle_states(p,x) for x in (xx,1-xx)]
        pv=rng.uniform(4.5e6,5.5e6,512)
        l,v=[lle_states(pv,np.full(len(pv),x)) for x in (XBIN,1-XBIN)]
        return libs,calibration(l,v,slice(0,256)),calibration(l,v,slice(256,None))
    if name=='binary':
        p=np.linspace(.50e6,5e6,705,endpoint=False)+221.
        ties=pr_ties(np.full(len(p),300.),p)
        libs=[]
        for ph,tie in zip(PHASES,ties):
            d=npz(CODE/'figure3_support_compression'/f'binary_{ph}_pools.npz')
            ii=rng.choice(len(d['candidate_eta']),1100,replace=False)
            hom=Library(*(d['candidate_'+k][ii] for k in ('eta','phi','q')),np.zeros(len(ii),bool))
            libs.append(joined(tie,hom))
        p=rng.uniform(.55e6,4.95e6,360)
        l,v=pr_ties(np.full(len(p),300.),p)
        return libs,calibration(l,v,slice(0,200)),calibration(l,v,slice(200,None))
    if name=='noniso':
        folder=POOL/'nonisothermal_full_domain'
        libs=[convert(npz(folder/f'candidate_{ph}.npz')) for ph in PHASES]
        l,v=[convert(npz(folder/f'validation_{ph}.npz')) for ph in PHASES]
        ii=rng.choice(np.flatnonzero(l.boundary & v.boundary),640,replace=False)
        return libs,calibration(l,v,ii[:384]),calibration(l,v,ii[384:])
    if name=='brine':
        folder=POOL/'brine_data_expanded'
        def pair(split):
            a,b=[convert(npz(folder/f'{split}_{ph}.npz')) for ph in ('liquid','gas')]
            ties=npz(folder/f'{split}_ties.npz')
            n=len(ties['T'])
            # Salt has identically zero molar concentration in the gas.
            b.eta=np.c_[b.eta,np.zeros(len(b.eta))]
            b.eta[:n,-1]=ties['eta'][:,-1]
            b.q=np.c_[b.q,np.zeros(len(b.q))]
            for lib in [a,b]:lib.boundary=np.arange(len(lib.phi))<n
            if not np.allclose(a.eta[:n],ties['eta']):raise ValueError('tie alignment')
            return a,b,n
        a,b,_=pair('train');l,v,n=pair('monitor')
        return [a,b],calibration(l,v,np.arange(0,n,2)),calibration(l,v,np.arange(1,n,2))
    if name=='flow':
        folder=POOL/'ternary_final'
        libs=[convert(npz(folder/f'candidate_{ph}.npz')) for ph in PHASES]
        scale=libs[0].eta[:,1:].std(0)
        for j in (0,1):
            from scipy.spatial import cKDTree
            other=libs[1-j]
            gap=cKDTree(other.eta[:,1:]/scale).query(libs[j].eta[:,1:]/scale)[0]
            libs[j].boundary=gap<1e-5
        sys.path.insert(0,str(POOL/'ternary_solver_src'))
        from thermo import PengRobinsonFlash
        eos=PengRobinsonFlash();rows=[]
        while len(rows)<320:
            p=rng.uniform(1.85e6,3.35e6)
            z=rng.dirichlet([1.5,1.4,2])
            f=eos.flash(p,z)
            if f['phase']!='two':continue
            nu=eos.chemical_potential_coordinate(p,z,f)
            rows.append((np.r_[-1/(R*320),nu],p/(R*320),np.r_[0.,f['cL']],np.r_[0.,f['cV']]))
        e,phi,ql,qv=map(np.array,zip(*rows))
        c=Calibration(e,np.c_[phi,phi],np.stack([ql,qv],1),'tie',slice(1,None))
        return libs,subcal(c,slice(0,192)),subcal(c,slice(192,None))
    raise ValueError(name)

CONFIG={
 'six':dict(initial=32,floor=160,cap=256,batch=16,tau=.04,gap=.4,composition=.004),
 'binary':dict(initial=160,floor=768,cap=1400,batch=48,tau=.035,gap=.15,composition=.00035),
 'lle':dict(initial=32,floor=128,cap=448,batch=12,tau=.0003,gap=.0005,composition=.0001),
 'noniso':dict(initial=1100,floor=3200,cap=4800,batch=64,tau=.12,gap=.8,composition=.004),
 'flow':dict(initial=1050,floor=2460,cap=2600,batch=32,tau=.65,gap=3.,composition=.02,factors=[.98,1.,1.02]),
 'brine':dict(initial=420,floor=1400,cap=4000,batch=64,tau=2.,gap=8.,composition=.006)
}
