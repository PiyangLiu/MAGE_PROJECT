"""Fully implicit MAGE and Peng–Robinson flow formulations."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if "long" not in np.__dict__:
    np.long = np.int64
if "ulong" not in np.__dict__:
    np.ulong = np.uint64
if "bool" not in np.__dict__:
    np.bool = np.bool_

HERE = Path(__file__).resolve().parent
INPUT = HERE / "input_pools"
SOLVER = INPUT / "ternary_solver_src"
sys.path.insert(0, str(SOLVER))
from solvers import MAGEGlobalSolver, PRGlobalSolver  # noqa: E402
def compare(mage,pr,me,pe):
    d=mage.merge(pr,on=['accepted_step','cell'],suffixes=('_mage','_pr'))
    d['phase_match']=d.phase_mage==d.phase_pr
    d['P_relative_error']=np.abs(d.P_MPa_mage-d.P_MPa_pr)/np.maximum(np.abs(d.P_MPa_pr),1e-30)
    for c in ['CH4','CO2','nC4']:
        d[f'z_{c}_abs_error']=np.abs(d[f'z_{c}_mage']-d[f'z_{c}_pr'])
    d['S_abs_error']=np.abs(d.S_mage-d.S_pr)
    evcols=['accepted_step','cell','from_phase','to_phase']
    em=me[evcols].sort_values(evcols).reset_index(drop=True)
    ep=pe[evcols].sort_values(evcols).reset_index(drop=True)
    events_identical=em.equals(ep)
    zerr=d[[f'z_{c}_abs_error' for c in ['CH4','CO2','nC4']]].to_numpy()
    summary={
      'space_time_states':int(len(d)),
      'phase_state_match_fraction':float(d.phase_match.mean()),
      'phase_state_mismatches':int((~d.phase_match).sum()),
      'phase_events_MAGE':int(len(me)),'phase_events_PR':int(len(pe)),
      'phase_event_step_cell_transition_identity':bool(events_identical),
      'pressure_relative_error_mean':float(d.P_relative_error.mean()),
      'pressure_relative_error_max':float(d.P_relative_error.max()),
      'composition_absolute_error_mean':float(zerr.mean()),
      'composition_absolute_error_max':float(zerr.max()),
      'gas_saturation_absolute_error_mean':float(d.S_abs_error.mean()),
      'gas_saturation_absolute_error_max':float(d.S_abs_error.max()),
    }
    return d,summary


def shared_offset(pool: dict, orders: dict[str, np.ndarray], tau: float) -> float:
    diffs = []
    for phase in ("liquid", "vapor"):
        ids = orders[phase]
        eta = pool[f"{phase}_eta"][ids]
        phi = pool[f"{phase}_phi"][ids]
        q = pool[f"{phase}_q"][ids]
        vals = []
        for lo in range(0, len(pool[f"{phase}_eta"]), 256):
            e = pool[f"{phase}_eta"][lo:lo + 256]
            logits = phi[None, :] + np.einsum("nmd,md->nm", e[:, None, :] - eta[None, :, :], q)
            scaled = logits / tau
            m = np.max(scaled, axis=1, keepdims=True)
            vals.append(tau * (m[:, 0] + np.log(np.exp(scaled - m).sum(1)) - np.log(len(ids))))
        diffs.append(pool[f"{phase}_phi"] - np.concatenate(vals))
    return float(np.mean(np.concatenate(diffs)))
