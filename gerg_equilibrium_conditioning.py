"""Reproduce the fixed-feed Jacobian and finite-library contact diagnostics."""
from pathlib import Path
import csv
import numpy as np

import argparse
from threadpoolctl import threadpool_limits

def evaluate_diagnostics(base, output):
    with (base/'gerg_random.csv').open() as f:
        rows = list(csv.DictReader(f))
    r = max((r for r in rows if r['reference_class']=='two-phase'), key=lambda r: float(r['beta_absolute_error']))
    with (base/'gerg_tie_line_coordinates.csv').open() as f:
        coords = {x['point']:np.array([float(x[k]) for k in ('eta_T','eta_CO2','eta_CH4','eta_nC4')]) for x in csv.DictReader(f) if x['state_index']==r['state_index']}
    R = 8.31446261815324
    P = float(r['pressure_Pa']); T = float(r['temperature_K']); scale = P/(R*T)
    z = np.array([float(r['z_'+k]) for k in ('CO2','CH4','nC4')])
    a = np.load(base/'gerg_supports.npz')
    phases = ('liquid','vapor')

    def branch(phase, eta):
        q = a[phase+'_q']; tau = float(a['tau_'+phase]); L = a[phase+'_phi'] + np.sum(q*(eta-a[phase+'_eta']),axis=1)
        top=L.max(); wt=np.exp((L-top)/tau); w=wt/wt.sum()
        phi=top+tau*np.log(wt.mean())+float(a['shared_offset'])
        c=w@q[:,1:]; d=q[:,1:]-c
        H=(d.T*w)@d/tau; x=c/c.sum(); D=(H-x[:,None]*H.sum(axis=0))/c.sum()
        return phi,c,x,D

    def evaluate(w):
        l,g = [branch(p,np.r_[coords['GERG coexistence'][0],w[:3]]) for p in phases]
        beta=w[3]
        F=np.r_[l[0]/scale-1,g[0]/scale-1,((1-beta)*l[2]+beta*g[2]-z)[:2]]
        J=np.vstack([np.r_[l[1]/scale,0],np.r_[g[1]/scale,0],np.c_[((1-beta)*l[3]+beta*g[3])[:2],(g[2]-l[2])[:2]]])
        return F,J

    out=[]
    for name,key in [('GERG coexistence','reference_beta'),('MAGE coexistence','mage_beta')]:
        w=np.r_[coords[name][1:],float(r[key])]; F,J=evaluate(w)
        sv=np.linalg.svd(J,compute_uv=False)
        h=1e-6; fd=np.column_stack([(evaluate(w+h*e)[0]-evaluate(w-h*e)[0])/(2*h) for e in np.eye(4)])
        err=np.max(np.abs(J-fd)); assert err<1e-5
        out.append(dict(point=name,state_index=r['state_index'],sigma_max=sv[0],sigma_2=sv[1],sigma_3=sv[2],sigma_min=sv[-1],condition_number=sv[0]/sv[-1],residual_norm=np.linalg.norm(F),max_jacobian_fd_error=err))
    with (output/'gerg_equilibrium_conditioning.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0])); writer.writeheader(); writer.writerows(out)
    print(*out,sep='\n')
    contact=[]
    for p in phases:
        q=a[p+'_q']; eta=a[p+'_eta']; phi=a[p+'_phi']; deficit=[]
        for j in range(0,len(q),200):
            L=eta[j:j+200]@q.T+phi-np.einsum('ij,ij->i',q,eta)
            deficit.extend(L.max(axis=1)-phi[j:j+200])
        contact.append(dict(phase=p,supports=len(q),max_library_contact_deficit_mol_m3=max(deficit),min_component_density_mol_m3=q[:,1:].min()))
    with (output/'gerg_support_contact.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(contact[0])); writer.writeheader(); writer.writerows(contact)
    print(*contact,sep='\n')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parent / 'figure_data' / 'Figure4')
    parser.add_argument("--out", type=Path, default=Path("gerg_diagnostics"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        evaluate_diagnostics(args.data, args.out)
