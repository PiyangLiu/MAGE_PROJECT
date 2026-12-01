"""Thermodynamic reference models and material inputs."""
from pathlib import Path
import os, sys
import numpy as np
from scipy.optimize import brentq
from selector import Library,R,ROOT

CODE=ROOT/'reference_repository'/'code'
POOL=CODE/'flow_inputs'/'input_pools'
sys.path.insert(0,str(CODE/'common'))
from mage_core import PREOS,pr_massieu_from_c,RegularHelmholtzLLE
PHASES=('liquid','vapor')
def npz(p):
    with np.load(p,allow_pickle=False) as f:return dict(f)

def lle_states(p,x):
    # For the manuscript free energy, p=sum(c_i mu_i)-f=p0+K/2*((c/c0)^2-1).
    c=1e4*np.sqrt(1+2*(p-5e6)/1e9)
    mix=x*np.log(x)+(1-x)*np.log(1-x)+3*x*(1-x)
    deriv=np.log(x/(1-x))+3*(1-2*x)
    common=1e9*(c-1e4)/1e8/(R*300)
    e=np.c_[np.full(len(p),-1/(R*300)),common+mix+(1-x)*deriv,common+mix-x*deriv]
    q=np.c_[.5e9*((c-1e4)/1e4)**2-5e6,c*x,c*(1-x)]
    return Library(e,p/(R*300),q,np.isclose(x,XBIN)|np.isclose(x,1-XBIN))
XBIN=brentq(lambda x:np.log(x/(1-x))+3*(1-2*x),.001,.2)
