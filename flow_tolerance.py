"""Repeat the two trajectories with matched nonlinear stopping criteria."""
from pathlib import Path
import argparse
import pandas as pd
from flow_run import POOL,ROOT,MAGEGlobalSolver,PRGlobalSolver,compare
from selector import dump
from threadpoolctl import threadpool_limits
def run(out, model_directory=None):
    for case,config,grid in [('primary','ternary_benchmark_config.json','ternary_time_grid.csv'),('alternate','alternate_schedule/caseC_config.json','alternate_schedule/caseC_time_grid.csv')]:
        outdir=out/case;outdir.mkdir(parents=True,exist_ok=False)
        ref=model_directory or ROOT/'models/flow';frames=[];events=[]
        for tag,solver in [('MAGE',MAGEGlobalSolver(POOL/config,ref)),('PR',PRGlobalSolver(POOL/config))]:
            df,event,mb,stats=solver.run(pd.read_csv(POOL/grid),outdir,optimizer_tolerance=1e-11,residual_tolerance=1.e-6,max_nfev=5000)
            cols=['accepted_step','time_s','nfev','residual_max']
            step=df[cols].drop_duplicates().copy()
            step['phase_events']=step.accepted_step.map(event.accepted_step.value_counts()).fillna(0).astype(int)
            step.to_csv(outdir/f'{tag}_nonlinear_steps.csv',index=False)
            frames.append(df);events.append(event)
        frame,stats=compare(*frames,*events)
        frame.to_csv(outdir/'pointwise.csv',index=False)
        dump(outdir/'result.json',dict(stats))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='controls/flow_tolerance');a=ap.parse_args()
    threadpool_limits(1);run(ROOT/a.out)
