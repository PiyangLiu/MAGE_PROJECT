"""Eliminate gas pressure and liquid pressure before bracketing the salt balance."""
import numpy as np
from selector import R

def level(base,slope,target,tau):
    # target and base are in physical Massieu units. Every eliminated
    # concentration is positive, so these are rigorous brackets per row.
    lo=np.min((target[:,None]-base)/slope,1)
    hi=np.min((target[:,None]+tau*np.log(len(slope))-base)/slope,1)
    v=hi.copy()
    for _ in range(90):
        plane=base+v[:,None]*slope
        top=plane.max(1);w=np.exp((plane-top[:,None])/tau);total=w.sum(1);w/=total[:,None]
        f=top+tau*np.log(total/len(slope))-target
        if max(abs(f))<1e-9:break
        low=f<0;lo=np.where(low,v,lo);hi=np.where(low,hi,v)
        new=v-f/(w@slope)
        valid=(new>=lo)&(new<=hi)
        v=np.where(abs(f)<3e-10,v,np.where(valid,new,(lo+hi)/2))
    return v,w
def trace(models,tau,t,p,z,start):
    l,g=models;tl,tg=tau;target=p/(R*t);temp=-1/(R*t)
    def base(m):
        return m.phi-(m.eta*m.q).sum(1)+temp[:,None]*m.q[:,0]
    gl=base(g);ll=base(l);gc=g.q[:,1:];lc=l.q[:,1:]
    def at(d):
        h,wg=level(gl+d[:,None]*gc[:,1],gc[:,:2].sum(1),target,tg)
        water=h+d
        salt,wl=level(ll+h[:,None]*lc[:,0]+water[:,None]*lc[:,1],lc[:,2],target,tl)
        y=wg@gc;x=wl@lc
        x/=x.sum(1)[:,None];y/=y.sum(1)[:,None]
        b=(z[:,0]-x[:,0])/(y[:,0]-x[:,0])
        return (1-b)*x[:,2]-z[:,2], np.c_[temp,h,water,salt], b,x,y
    d0=start[:,2]-start[:,1]
    center=at(d0)[0];lo=d0.copy();hi=d0.copy();fl=center.copy();fh=center.copy()
    for delta in [0.1,.35,1.,3.,8.,20.,50.,150.]:
        undec=np.signbit(fl)==np.signbit(fh)
        if not undec.any():break
        a=np.where(undec,d0-delta,lo);b=np.where(undec,d0+delta,hi)
        fa=at(a)[0];fb=at(b)[0]
        lo=np.where(undec,a,lo);hi=np.where(undec,b,hi)
        fl=np.where(undec,fa,fl);fh=np.where(undec,fb,fh)
    bracket=(np.signbit(fl)!=np.signbit(fh))
    for _ in range(56):
        mid=(lo+hi)/2
        fm=at(mid)[0]
        left=np.signbit(fm)==np.signbit(fl)
        lo=np.where(left,mid,lo);hi=np.where(left,hi,mid)
    f,e,b,x,y=at((lo+hi)/2)
    return bracket,e,b,x,y
