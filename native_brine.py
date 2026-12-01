"""Vectorized native Gibbs tangents for the paper's nonvolatile-salt gas/brine EOS."""
import numpy as np
from cases import CODE,npz
from selector import R,Library
COEF=npz(CODE/'non_pr_storage_or_brine_validation/reference_data/gibbs_reference.npz')
MW=.018015268
B=1.55e-5
def ingredients(t,p,m):
    a={k:np.polynomial.polynomial.polyval((t-360)/70,v) for k,v in COEF.items() if k!='salt'}
    dp=p-1e5;v=t/273.15-1
    lnH=np.log(1e6)+4.6449+3.3252*v-10.901*v*v+8.0526*v**3
    ks=.2898-1.4330*v+3.9584*v*v-3.1666*v**3
    vh=(19.615-7.640*v+33.425*v*v)*1e-6
    gw=a['gw']+a['vw']*(dp-.5*a['kw']*dp**2)
    gh=a['gh']+R*t*(lnH-np.log(1e5))+vh*(p-a['ps'])
    gs=1.7e-5*dp+80*(t*np.log(t/298.15)-t+298.15)
    f=2*m*(np.log(m)-1);fp=2*np.log(m)
    for j,coef in enumerate(COEF['salt']):
        power=(j+1)*.5
        term=np.polynomial.polynomial.polyval((t-360)/70,coef)*m**power
        f=f+term*m/(power+1);fp=fp+term
    return a,gw,gh,gs,ks,vh,f,fp
def dissolved(t,p,m):
    a,gw,gh,gs,ks,vh,f,fp=ingredients(t,p,m)
    b0=np.exp((a['gh']+B*(p-1e5)-gh)/(R*t)-ks*m)*p/1e5
    y0=np.exp((gw-a['gvw'])/(R*t)+MW*(f-m*fp))*1e5/p
    y=y0.copy()
    for _ in range(12):
        b=(1-y)*b0
        y=y0*np.exp(-MW*b*(1+ks*m))
    return b,y
def native(t,p,m,b,y,gas):
    def get(tt,all_values=False):
        a,gw,gh,gs,ks,vh,f,fp=ingredients(tt,p,m)
        if gas:
            n=np.stack([1-y,y,np.zeros_like(y)],1)
            muh=a['gh']+B*(p-1e5)+R*tt*np.log((1-y)*p/1e5)
            muw=a['gvw']+R*tt*np.log(y*p/1e5)
            mu=np.stack([muh,muw,np.zeros_like(y)],1)
            volume=R*tt/p+(1-y)*B
        else:
            n=np.stack([b,np.full(len(b),1/MW),m],1)
            mu=np.stack([gh+R*tt*(np.log(b)+ks*m),gw+R*tt*MW*(f-m*fp-b*(1+ks*m)),gs+R*tt*(fp+ks*b)],1)
            volume=a['vw']*(1-a['kw']*(p-1e5))/MW+b*vh+m*1.7e-5
        G=np.sum(n*mu,1)
        return (G,volume,n,mu) if all_values else G
    g,vol,n,mu=get(t,True)
    gu=np.imag(get(t+1e-25j))/1e-25
    q=np.c_[(g-t*gu)/vol-p,n/vol[:,None]]
    return Library(np.c_[-1/(R*t),mu/(R*t[:,None])],p/(R*t),q,np.ones(len(t),bool))
def pair(t,p,m,factors=(1.,1.)):
    b,y=dissolved(t,p,m)
    ok=(b>0)&(y>0)&(y<1)&(y*factors[1]<1)
    if not ok.all():t,p,m,b,y=[v[ok] for v in (t,p,m,b,y)]
    l=native(t,p,m,b*factors[0],y,False);g=native(t,p,m,b,y*factors[1],True)
    g.eta[:,-1]=l.eta[:,-1]
    return l,g
