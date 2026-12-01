"""Measure sensitivity to the smoothing scale on the 92-step ternary flow trajectory."""
import argparse
import contextlib
import copy
import io
import inspect
import re
from unittest.mock import patch
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from threadpoolctl import threadpool_limits

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repository', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--quality-output', type=Path, help='Optional summary of trajectory errors for every MAGE scale')
    args = parser.parse_args()
    repo = args.repository.resolve()
    sys.path.insert(0, str(repo))
    from flow_run import MAGEGlobalSolver, PRGlobalSolver, POOL, compare
    solver_module = inspect.getmodule(MAGEGlobalSolver)
    solve = solver_module.least_squares

    model = repo / 'models' / 'flow'
    settings = json.loads((model / 'mage_model_summary.json').read_text())
    grid = pd.read_csv(POOL / 'ternary_time_grid.csv')
    steps = []
    trajectories = {}
    with TemporaryDirectory() as directory, threadpool_limits(1):
        work = Path(directory)
        shutil.copy2(model / 'mage_ternary.npz', work)
        for method, multiplier in [('MAGE', 1.0), ('MAGE', 0.8), ('MAGE', 0.6), ('PR', None)]:
            config = POOL / 'ternary_benchmark_config.json'
            if method == 'MAGE':
                tau = settings['tau'] * multiplier
                (work / 'mage_model_summary.json').write_text(json.dumps(dict(settings, tau=tau)))
                solver = MAGEGlobalSolver(config, work)
            else:
                tau = None
                solver = PRGlobalSolver(config)
            iterations = []

            def record_iterations(fun, x0, **kwargs):
                # Four-variable inverse solves map the initial and inlet states.
                if x0.size == 4:
                    return solve(fun, x0, **kwargs)
                log = io.StringIO()
                with contextlib.redirect_stdout(log):
                    result = solve(fun, x0, verbose=2, **kwargs)
                # SciPy labels the initial point as iteration zero.
                rows = re.findall(r'^\s*(\d+)\s+\d+\s+[0-9.]+e[+-]\d+', log.getvalue(), re.MULTILINE)
                if not rows or int(rows[0]) != 0:
                    raise RuntimeError('Missing iteration table for global solve')
                iterations.append(int(rows[-1]))
                return result

            with patch.object(solver_module, 'least_squares', record_iterations):
                states, events, _, _ = solver.run(grid, work, optimizer_tolerance=1e-11,
                                             residual_tolerance=1e-6, max_nfev=5000)
            per_step = states.drop_duplicates('accepted_step')[['accepted_step','time_s','nfev','residual_max']].copy()
            per_step.insert(0, 'tau_mol_m3', tau)
            per_step.insert(0, 'scale_multiplier', multiplier)
            per_step.insert(0, 'method', method)
            per_step['nonlinear_iterations'] = iterations
            steps.append(per_step)
            if args.quality_output is not None:
                trajectories[(method, multiplier)] = (copy.deepcopy(states), copy.deepcopy(events))
            print(method, multiplier, per_step.nonlinear_iterations.sum(), per_step.nonlinear_iterations.median(), flush=True)
    pd.concat(steps, ignore_index=True).to_csv(args.output, index=False)
    if args.quality_output is not None:
        pr_states, pr_events = trajectories[('PR', None)]
        quality_rows = []
        for multiplier in (1.0, 0.8, 0.6):
            mage_states, mage_events = trajectories[('MAGE', multiplier)]
            paired, quality = compare(mage_states, pr_states, mage_events, pr_events)
            p_abs = (paired['P_MPa_mage'] - paired['P_MPa_pr']).abs()
            z_errors = paired[['z_CH4_abs_error','z_CO2_abs_error','z_nC4_abs_error']]
            quality_rows.append(dict(scale_multiplier=multiplier, cell_time_states=len(paired),
                pressure_MAE_Pa=1e6*p_abs.mean(), pressure_mean_relative_error=paired['P_relative_error'].mean(),
                overall_composition_MAE=z_errors.to_numpy().mean(), saturation_MAE=paired['S_abs_error'].mean(),
                phase_state_mismatches=quality['phase_state_mismatches'],
                phase_event_step_cell_transition_identity=quality['phase_event_step_cell_transition_identity']))
        pd.DataFrame(quality_rows).to_csv(args.quality_output, index=False)

if __name__ == '__main__':
    main()
