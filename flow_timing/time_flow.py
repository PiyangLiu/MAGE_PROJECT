"""Time the supplied flow implementations, starting with a frozen model and a prescribed grid."""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--pairs', type=int, default=4)
    args = parser.parse_args()
    repo = args.repository.resolve()
    sys.path.insert(0, str(repo))
    from flow_run import MAGEGlobalSolver, PRGlobalSolver, POOL, compare
    args.out.mkdir(parents=True, exist_ok=False)
    records = []
    with threadpool_limits(1):
        for schedule, config_name, grid_name in [
            ('primary','ternary_benchmark_config.json','ternary_time_grid.csv'),
            ('alternate','alternate_schedule/caseC_config.json','alternate_schedule/caseC_time_grid.csv')]:
            config = POOL/config_name
            grid = pd.read_csv(POOL/grid_name)
            for pair in range(1, args.pairs+1):
                order = ['MAGE','PR'] if pair%2 else ['PR','MAGE']
                states, events = {}, {}
                for order_index, method in enumerate(order):
                    out = args.out/schedule/str(pair)/method
                    out.mkdir(parents=True)
                    start = time.perf_counter()
                    cpu_start = time.process_time()
                    solver = MAGEGlobalSolver(config,repo/'models/flow') if method=='MAGE' else PRGlobalSolver(config)
                    states[method],events[method],_,stats=solver.run(grid,out,optimizer_tolerance=1e-11,residual_tolerance=1e-6,max_nfev=5000)
                    end = time.perf_counter()
                    records.append(dict(schedule=schedule,pair=pair,position=order_index+1,method=method,wall_s=end-start,
                        cpu_s=time.process_time()-cpu_start, integration_s=stats['runtime_s'],
                        residual_calls=stats['global_residual_evaluations'],
                        optimizer_nfev=int(states[method].drop_duplicates('accepted_step').nfev.sum()),
                        residual_max=stats['max_scaled_residual']))
                _,quality=compare(states['MAGE'],states['PR'],events['MAGE'],events['PR'])
                assert quality['phase_state_mismatches']==0 and quality['phase_event_step_cell_transition_identity']
                pd.DataFrame(records).to_csv(args.out/'flow_timing.csv',index=False)
                print(schedule,pair,[(r['method'],round(r['wall_s'],3)) for r in records[-2:]],flush=True)
if __name__=='__main__':
    main()
