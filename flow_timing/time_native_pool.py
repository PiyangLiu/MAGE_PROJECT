from pathlib import Path
import argparse
import json
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits

TERNARY_OPERATING_CENTERS = np.asarray([
    [0.04, 0.08, 0.88], [0.08, 0.12, 0.80], [0.15, 0.15, 0.70],
    [0.25, 0.20, 0.55], [0.35, 0.23, 0.42], [0.45, 0.25, 0.30],
    [0.55, 0.25, 0.20], [0.65, 0.20, 0.15],
])


def ternary_operational_sample(eos, target_counts, seed, concentration=55.0, prefix=None):
    """Generate PR states around the declared flow operating envelope."""
    rng = np.random.default_rng(seed)
    rows = []
    accepted = {phase: 0 for phase in target_counts}
    attempts = 0
    limit = 250 * max(1, sum(target_counts.values()))
    while any(accepted[k] < target_counts[k] for k in target_counts):
        if prefix is not None and accepted["liquid"]+accepted["two-phase"]>=prefix[0] and accepted["vapor"]+accepted["two-phase"]>=prefix[1]:
            break
        attempts += 1
        if attempts > limit:
            raise RuntimeError(f"ternary operational sampling stalled: {accepted}")
        pressure = rng.uniform(1.25e6, 3.25e6)
        center = TERNARY_OPERATING_CENTERS[rng.integers(len(TERNARY_OPERATING_CENTERS))]
        composition = rng.dirichlet(concentration * center + 1.0)
        try:
            state = eos.flash(320.0, pressure, composition)
        except Exception:
            continue
        phase = state["phase"]
        if state["success"] and phase in accepted and accepted[phase] < target_counts[phase]:
            rows.append((pressure, composition, state))
            accepted[phase] += 1
    return rows, attempts


def phase_data_from_rows(eos, rows):
    out = {"liquid": [], "vapor": []}
    for P, z, r in rows:
        if r["phase"] == "liquid": phases = [("liquid", z)]
        elif r["phase"] == "vapor": phases = [("vapor", z)]
        else: phases = [("liquid", r["x"]), ("vapor", r["y"])]
        for ph, x in phases:
            st = eos.state(320.0, P, x, ph); tr = pr_massieu_from_c([320.0], [st["c"]], eos.names)
            out[ph].append({"T": 320.0, "P": P, "x": x, "eta": tr["eta"][0], "phi": tr["phi"][0], "q": tr["q"][0]})
    return {ph: {k: np.asarray([r[k] for r in rs]) for k in ("T", "P", "x", "eta", "phi", "q")} for ph, rs in out.items()}



if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('repository',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--prefix-only',action='store_true')
    args=ap.parse_args()
    repo=args.repository.resolve()
    sys.path.insert(0,str(repo/'reference_repository/code/common'))
    from mage_core import PREOS,pr_massieu_from_c
    with threadpool_limits(1):
        start=time.perf_counter()
        eos=PREOS(('CH4','CO2','nC4'))
        z0=np.array([.04,.08,.88]);zin=np.array([.45,.25,.30]);Pin=3e6;Pout=1.5e6
        pressures=np.linspace(Pin-(Pin-Pout)*.5/6,Pout+(Pin-Pout)*.5/6,6)
        anchors=[(Pin,zin,eos.flash(320.,Pin,zin))]+[(p,z0,eos.flash(320.,p,z0)) for p in pressures]
        head=phase_data_from_rows(eos,anchors)
        prefix=(1331-len(head['liquid']['phi']),1572-len(head['vapor']['phi'])) if args.prefix_only else None
        groups,attempts=ternary_operational_sample(eos,{'liquid':236,'two-phase':1421,'vapor':543},20261071,prefix=prefix)
        cloud=phase_data_from_rows(eos,groups)
        pools={ph:{k:np.concatenate([head[ph][k],v]) for k,v in branch.items()} for ph,branch in cloud.items()}
        elapsed=time.perf_counter()-start
        rows=[]
        for ph,branch in pools.items():
            truth=np.load(repo/'reference_repository/code/flow_inputs/input_pools/ternary_final'/('candidate_'+ph+'.npz'))
            n=len(truth['phi'])
            for key in truth.files:
                np.testing.assert_allclose(branch[key][:n],truth[key],rtol=2e-12,atol=5e-10)
            rows.append(n)
        args.output.write_text(json.dumps(dict(raw_candidate_generation_s=elapsed,library_input_counts=rows,reference_draws=attempts),indent=2))
        print(elapsed, rows, flush=True)
