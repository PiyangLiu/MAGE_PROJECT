"""Time the first flow trajectory, including generation of all model inputs from the PR EOS."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import time_native_pool as native

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('repository',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--complete-cloud',action='store_true')
    ap.add_argument('--compare-build',type=Path,help='Complete-cloud build to compare element by element')
    args=ap.parse_args();repo=args.repository.resolve();out=args.output.resolve()
    materials=repo/'construction/materials'; pools=repo/'reference_repository/code/flow_inputs/input_pools'
    sys.path[:0]=[str(materials),str(repo/'reference_repository/code/common')]
    from cases import setup,CONFIG
    import cases as prep_cases
    from selector import select
    from mage_core import PREOS,pr_massieu_from_c
    native.pr_massieu_from_c=pr_massieu_from_c
    # The common selector and material preselector use distinct local modules.
    for name in ('selector','cases'):sys.modules.pop(name)
    sys.path.remove(str(materials));sys.path.insert(0,str(repo))
    from common_fit import select_common
    from flow_run import export, shared_offset, MAGEGlobalSolver
    sys.path.insert(0,str(pools/'ternary_solver_src'))
    out.mkdir(parents=True,exist_ok=False)
    raw=out/'native';(raw/'ternary_final').mkdir(parents=True)
    with threadpool_limits(1):
        start=time.perf_counter();eos=PREOS(('CH4','CO2','nC4'));T=320.
        z0=np.array([.04,.08,.88]);zin=np.array([.45,.25,.30])
        pressures=np.linspace(2.875e6,1.625e6,6)
        anchors=[(3e6,zin,eos.flash(T,3e6,zin))]+[(v,z0,eos.flash(T,v,z0)) for v in pressures]
        head=native.phase_data_from_rows(eos,anchors)
        prefix=None if args.complete_cloud else (1331-len(head['liquid']['phi']),1572-len(head['vapor']['phi']))
        rows,attempts=native.ternary_operational_sample(eos,{'liquid':236,'two-phase':1421,'vapor':543},20261071,prefix=prefix)
        cloud=native.phase_data_from_rows(eos,rows)
        pool={}
        for ph,n in [('liquid',1331),('vapor',1572)]:
            data={k:np.concatenate([head[ph][k],v])[:n] for k,v in cloud[ph].items()}
            np.savez_compressed(raw/'ternary_final'/f'candidate_{ph}.npz',**data)
            pool.update({ph+'_'+k:v for k,v in data.items()})
        raw_time=time.perf_counter()
        prep_cases.POOL=raw
        libs,cal,tune=setup('flow')
        material,tau=select(libs,cal,tune,CONFIG['flow'],out/'material')
        with np.load(out/'material/supports.npz') as a:
            order={ph:a[f'index{k}'] for k,ph in enumerate(('liquid','vapor'))}
            off=shared_offset(pool,order,float(tau[0]))
            payload={k:a[k] for k in a if not k.startswith('index')}
        np.savez_compressed(out/'library.npz',**payload,shared_offset=off)
        pre_time=time.perf_counter()
        select_common('flow',out/'library.npz',out/'model')
        export(out/'model')
        prep_end=time.perf_counter()
        solver=MAGEGlobalSolver(pools/'ternary_benchmark_config.json',out/'model')
        grid=pd.read_csv(pools/'ternary_time_grid.csv')
        states,events,_,stats=solver.run(grid,out/'trajectory',optimizer_tolerance=1e-11,residual_tolerance=1e-6,max_nfev=5000)
        end=time.perf_counter()
        if args.compare_build:
            for filename in ['native/ternary_final/candidate_liquid.npz','native/ternary_final/candidate_vapor.npz','library.npz','model/supports.npz']:
                with np.load(out/filename) as a,np.load(args.compare_build/filename) as ref:
                    for k in ref:np.testing.assert_array_equal(a[k],ref[k])
        truth=pd.read_csv(repo/'figure_data/Figure5/pr_global_states.csv')
        ref_events=pd.read_csv(repo/'figure_data/Figure5/pr_phase_events.csv')
        ids=['accepted_step','cell','from_phase','to_phase']
        assert (states.phase_mage.values==truth.phase_pr.values).all() and events[ids].equals(ref_events[ids])
        result=dict(first_use_wall_s=end-start,raw_s=raw_time-start,preselection_s=pre_time-raw_time,
                    selection_and_export_s=prep_end-pre_time,trajectory_s=end-prep_end,raw_draws=attempts,
                    phase_matches=len(states),events=len(events),max_residual=stats['max_scaled_residual'])
        (out/'timing.json').write_text(json.dumps(result,indent=2))
        print(result,flush=True)
if __name__=='__main__':main()
