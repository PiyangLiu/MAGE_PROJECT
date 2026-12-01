"""Evaluate the SI potential bound restricted to the symmetric coexistence line."""
import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from cases import lle_states,XBIN,npz
from selector import ROOT,R,fields,Library
def run(out):
    out.mkdir(exist_ok=True,parents=True);a=npz(ROOT/'models/lle/supports.npz')
    grid=np.linspace(4.5e6,5.5e6,1201);curvature=R*300*1e8/1e9
    rows=[]
    for k,x in enumerate([XBIN,1-XBIN]):
        d=lle_states(grid,np.full(len(grid),x))
        lib=Library(a[f'eta{k}'],a[f'phi{k}'],a[f'q{k}'],np.zeros(len(a[f'phi{k}']),bool))
        q=lib.q;exact=np.flatnonzero(abs(q[:,1]/q[:,1:].sum(1)-x)<1e-12)
        start=d.eta[0];h=d.eta[:,1]-start[1];u=lib.eta[:,1]-start[1]
        # Minimise the exact quadratic reference minus each affine plane on the interval.
        hstar=np.clip((q[:,1:].sum(1)-d.q[0,1:].sum())/curvature,0,h[-1])
        fstar=d.phi[0]+d.q[0,1:].sum()*hstar+.5*curvature*hstar**2
        lstar=lib.phi+((start-lib.eta)*q).sum(1)+hstar*q[:,1:].sum(1)
        if min(fstar-lstar)<-1e-8:raise ValueError('Envelope exceeds the restricted quadratic potential')
        selected=[exact[np.argmin(abs(u[exact]))]]
        for count in [2,4,8,16,32,len(exact),len(q)]:
            while len(selected)<min(count,len(exact)):
                dist=abs(u[exact,None]-u[selected]).min(1)
                dist[np.isin(exact,selected)]=-1
                selected.append(exact[dist.argmax()])
            ids=selected if count<len(q) else np.arange(len(q))
            nodes=np.sort(u[selected]);places=np.r_[0.,h[-1],.5*(nodes[1:]+nodes[:-1])]
            places=places[(places>=0)&(places<=h[-1])]
            delta=abs(places[:,None]-nodes).min(1).max()
            tau=a['tau'][k];gauge=abs(float(a['shared_offset']))
            bound=.5*curvature*delta**2+tau*np.log(len(ids))+gauge
            pred=fields(lib.subset(ids),d.eta,tau)[0]+float(a['shared_offset'])
            measured=abs(d.phi-pred).max()
            if measured>bound+1e-8:raise ValueError('Bound exceeded')
            rows.append(dict(branch=k,M=len(ids),lambda_directional=curvature,delta_max=delta,tau=tau,smoothing_bound=tau*np.log(len(ids)),potential_bound=bound,max_measured=measured,samples=len(grid)))
    df=pd.DataFrame(rows);df.to_csv(out/'lle_line_bound.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(5.6,3.6),layout='constrained')
    for k,g in df.groupby('branch'):
        ax.loglog(g.M,g.potential_bound,marker='o',label=f'L{k+1} upper bound')
        ax.loglog(g.M,g.max_measured,marker='x',linestyle='--',label=f'L{k+1} observed')
    ax.set(xlabel='Supports in one branch',ylabel='Absolute Massieu potential error');ax.legend(fontsize=8);ax.grid(alpha=.18)
    fig.savefig(out/'lle_line_bound.pdf');plt.close(fig)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='controls');a=ap.parse_args();threadpool_limits(1);run(ROOT/a.out)
