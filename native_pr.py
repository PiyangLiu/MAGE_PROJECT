"""Vectorized evaluation of the repository's PR equations for native tangent exchanges."""
import numpy as np
from cases import PREOS
from selector import R,Library
from mage_core import ideal_gas_standard_state
EOS=PREOS()
def state(t,p,x,vapor,caloric=True):
    t,p,x=np.broadcast_arrays(t,p,x)
    X=np.stack([x,1-x],-1)
    kap=.37464+1.54226*EOS.omega-.26992*EOS.omega**2
    b=.07780*R*EOS.Tc/EOS.Pc
    r=np.sqrt(.45724/EOS.Pc)*R*EOS.Tc
    a=r*(1+kap*(1-np.sqrt(t[:,None]/EOS.Tc)))
    da=-.5*r*kap/np.sqrt(t[:,None]*EOS.Tc)
    sm=(X*a).sum(1);am=sm**2;bm=X@b;dam=2*sm*(X*da).sum(1)
    A=am*p/(R*t)**2;B=bm*p/(R*t)
    u=B-1;v=A-3*B**2-2*B;w=-(A*B-B**2-B**3)
    h=v-u**2/3;k=2*u**3/27-u*v/3+w
    disc=(k/2)**2+(h/3)**3;rt=np.sqrt(np.maximum(disc,0))
    Z=np.cbrt(-k/2+rt)+np.cbrt(-k/2-rt)-u/3
    ii=disc<0
    if ii.any():
        hh=h[ii];ang=np.arccos(np.clip(-k[ii]/(2*np.sqrt(-(hh/3)**3)),-1,1))/3
        roots=2*np.sqrt(-hh[:,None]/3)*np.cos(ang[:,None]-2*np.pi*np.arange(3)/3)-u[ii,None]/3
        roots[roots<=B[ii,None]+1e-12]=np.nan
        Z[ii]=(np.nanmax if vapor else np.nanmin)(roots,axis=1)
    sq=np.sqrt(2.)
    lg=np.log((Z+(1+sq)*B)/(Z+(1-sq)*B))
    lp=(b/bm[:,None])*(Z[:,None]-1)-np.log(Z-B)[:,None]-(A*lg/(2*sq*B))[:,None]*(2*a/sm[:,None]-b/bm[:,None])
    nu=np.log(X*p[:,None]/1e5)+lp
    c=p/(Z*R*t)
    u0=-R*t
    if caloric:
        tu,idx=np.unique(t,return_inverse=True)
        h0,g0=zip(*[(a['h'],a['g']) for tt in tu for a in [ideal_gas_standard_state(tt,EOS.names)]])
        u0=u0+(X*np.array(h0)[idx]).sum(1)
        nu+=np.array(g0)[idx]/(R*t[:,None])
    energy=c*(u0+(t*dam-am)*lg/(2*sq*bm))
    return nu,Library(np.c_[-1/(R*t),nu],p/(R*t),np.c_[energy,c[:,None]*X],np.ones(len(t),bool))

def ties(t,p,caloric,extension=False):
    t,p=np.broadcast_arrays(t,p)
    x=np.clip(.05*p/1e6*(300/t)**3,.008,.44);y=np.clip(.91-.17*(t-300)/50-.12e6/p,.32,.97)
    def fun(a,b):return state(t,p,a,False,False)[0]-state(t,p,b,True,False)[0]
    for _ in range(35):
        f=fun(x,y)
        if abs(f).max()<1e-12:break
        dx=(fun(x+1e-6,y)-fun(x-1e-6,y))/2e-6
        dy=(fun(x,y+1e-6)-fun(x,y-1e-6))/2e-6
        J=np.stack([dx,dy],axis=2)
        step=np.einsum('nij,nj->ni',np.linalg.pinv(np.nan_to_num(J)),np.nan_to_num(f))
        # Retain the nontrivial physical root.
        scale=np.minimum(1,np.minimum.reduce([.42*x/(abs(step[:,0])+1e-16),.42*(1-y)/(abs(step[:,1])+1e-16),
                                              .4*(y-x)/(abs(step[:,0]-step[:,1])+1e-16)]))
        x=np.clip(x-scale*step[:,0],2e-6,1-2e-6);y=np.clip(y-scale*step[:,1],2e-6,1-2e-6)
    bad=~(abs(fun(x,y)).max(1)<1e-8)|(y-x<.01)
    keep=np.ones(len(t),bool)
    for i in np.flatnonzero(bad):
        for guess in [(.05,.8),(.2,.65),(.05,.45)]:
            a=EOS.binary_vle(t[i],p[i],guess)
            if a['success'] and a['y'][0]-a['x'][0]>.01:break
        else:
            if not extension:raise ArithmeticError((t[i],p[i]))
            keep[i]=False
            continue
        x[i],y[i]=a['x'][0],a['y'][0]
    return state(t[keep],p[keep],x[keep],False,caloric)[1],state(t[keep],p[keep],y[keep],True,caloric)[1]
