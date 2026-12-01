"""Evaluate branch generating potentials at the reference and MAGE tie-line coordinates.

Uses the fixed tangent supports and feed results supplied with the article.
"""
from pathlib import Path
import csv
import numpy as np

import argparse
from threadpoolctl import threadpool_limits

def evaluate_diagnostics(base, output):
    with (base / 'gerg_random.csv').open() as f:
        rows = list(csv.DictReader(f))
    two = [r for r in rows if r['reference_class'] == 'two-phase']
    r = max(two, key=lambda r: float(r['beta_absolute_error']))
    with (base / 'gerg_tie_line_coordinates.csv').open() as f:
        coords = {x['point']: np.array([float(x[k]) for k in ('eta_T','eta_CO2','eta_CH4','eta_nC4')]) for x in csv.DictReader(f) if x['state_index'] == r['state_index']}
    comps = ['CO2','CH4','nC4']
    R = 8.31446261815324
    out=[]
    with np.load(base / 'gerg_supports.npz') as a:
        for phase in ('liquid','vapor'):
            tau=float(a['tau_'+phase]); ref=np.array([float(r[f'reference_{phase}_{k}']) for k in comps])
            def evaluate(eta):
                q=a[phase+'_q']; L=a[phase+'_phi']+np.einsum('ij,ij->i',q,eta-a[phase+'_eta']); top=L.max(); w=np.exp((L-top)/tau)
                phi=top+tau*np.log(w.mean())+float(a['shared_offset']); density=w@q/w.sum(); x=density[1:]/density[1:].sum()
                return phi*R*float(r['temperature_K']), x
            p0,x0=evaluate(coords['GERG coexistence']); p1,x1=evaluate(coords['MAGE coexistence'])
            for i,k in enumerate(comps):
                out.append(dict(state_index=r['state_index'],phase=phase,component=k,reference_mole_fraction=ref[i],mage_at_reference_coordinates=x0[i],mage_at_predicted_coordinates=x1[i],local_gradient_composition_error=x0[i]-ref[i],coordinate_displacement_contribution=x1[i]-x0[i],total_composition_error=x1[i]-ref[i],pressure_error_at_reference_coordinates_Pa=p0-float(r['pressure_Pa']),pressure_error_at_predicted_coordinates_Pa=p1-float(r['pressure_Pa'])))
            np.testing.assert_allclose(x1,[float(r[f'mage_{phase}_{k}']) for k in comps],atol=1e-9,rtol=0)
    with (output/'gerg_partition_error_decomposition.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]));writer.writeheader();writer.writerows(out)
    print(f"State {r['state_index']}: {len(rows)} feeds; {len(two)} two-phase; phase-label matches {sum(x['phase_match']=='True' for x in rows)}; max beta error {r['beta_absolute_error']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parent / 'figure_data' / 'Figure4')
    parser.add_argument("--out", type=Path, default=Path("gerg_diagnostics"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        evaluate_diagnostics(args.data, args.out)
