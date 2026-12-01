"""Fully implicit downstream runs on the two original fixed time grids."""
import argparse,sys,json
import numpy as np
import pandas as pd
from cases import CODE,POOL,PHASES,npz
from selector import ROOT,dump
sys.path.insert(0,str(CODE/'flow_inputs'))
from run_flow_evaluation import shared_offset,MAGEGlobalSolver,PRGlobalSolver,compare
from threadpoolctl import threadpool_limits

def export(modeldir):
    a=npz(modeldir/'supports.npz')
    pool={}; orders={}; data={}
    for k,ph in enumerate(PHASES):
        lib=npz(POOL/'ternary_final'/f'candidate_{ph}.npz')
        orders[ph]=a[f'index{k}']
        for key in ('eta','phi','q'):
            pool[ph+'_'+key]=lib[key]
            data[ph+'_'+key]=a[f'{key}{k}']
    counts=list(map(len,orders.values()))
    assert counts[0]==counts[1] and a['tau'][0]==a['tau'][1]
    tau=float(a['tau'][0])
    np.savez_compressed(modeldir/'mage_ternary.npz',**data)
    offset=float(a['shared_offset']) if 'shared_offset' in a else shared_offset(pool,orders,tau)
    dump(modeldir/'mage_model_summary.json',dict(tau=tau,supports_per_phase=counts[0],
        shared_phi_offset=offset,source='coupled margin selection'))
def main():
    p=argparse.ArgumentParser();p.add_argument('which',choices=['export','primary','alternate'])
    p.add_argument('--run',default='runs');args=p.parse_args()
    threadpool_limits(1)
    md=ROOT/args.run/'flow'
    if args.which=='export':return export(md)
    second=args.which=='alternate'
    out=md/args.which;out.mkdir(exist_ok=False)
    cfg=POOL/('alternate_schedule/caseC_config.json' if second else 'ternary_benchmark_config.json')
    grid=pd.read_csv(POOL/('alternate_schedule/caseC_time_grid.csv' if second else 'ternary_time_grid.csv'))
    frames=[];events=[]
    for key,cls,params in [('MAGE',MAGEGlobalSolver,(cfg,md)),('PR',PRGlobalSolver,(cfg,))]:
        solver=cls(*params)
        df,event,steps,summary=solver.run(grid,out,optimizer_tolerance=1e-11,residual_tolerance=1e-6,max_nfev=5000)
        df.to_csv(out/f'{key}_states.csv',index=False);event.to_csv(out/f'{key}_events.csv',index=False)
        frames.append(df);events.append(event)
        (out/f'{key}_summary.json').write_text(json.dumps(summary,indent=2,default=float))
    detail,summary=compare(*frames,*events)
    detail.to_csv(out/'pointwise.csv',index=False)
    (out/'result.json').write_text(json.dumps(summary,indent=2,default=float))
    print(args.which,summary['phase_state_mismatches'],summary['space_time_states'],flush=True)
if __name__=='__main__':main()
