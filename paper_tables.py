"""Build numerical panel sources from the reproduced equilibrium and flow solutions."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay
from threadpoolctl import threadpool_limits

from cases import R, XBIN
from selector import ROOT

def write(table, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(destination, index=False)

def copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)

def gerg_tables(results, out):
    names = ("CO2", "CH4", "nC4")
    folder = results/"gerg/random"
    d = pd.read_csv(folder/"pointwise_results.csv", float_precision="round_trip")
    two = d[d.reference_class=="two-phase"]
    sums = json.loads((folder/"summary.json").read_text(encoding="utf8"))
    summary=dict(sample="Figure 4 evaluation sample", supports=sums["total_support_count"],
                          feeds=len(d), two_phase_feeds=len(two), matching_labels=int(d.phase_match.sum()),
                          strict_closures=int(d.mage_strict_closure.sum()),
                          two_phase_beta_MAE=two.beta_absolute_error.mean(),
                          two_phase_beta_max=two.beta_absolute_error.max())
    copy(folder/"pointwise_results.csv",out/"Figure4/gerg_random.csv")
    idx=int(two.loc[two.beta_absolute_error.idxmax(),"state_index"])
    coords=[]
    for model, file in (("GERG","reference_recomputed"),("MAGE","mage_predictions")):
        with np.load(folder/(file+".npz")) as values:
            eta=values["eta"][idx]
            coords.append(dict(state_index=idx,point=model+" coexistence",
                               **dict(zip(("eta_T",*("eta_"+c for c in names)),eta))))
    write(pd.DataFrame(coords),out/"Figure4/gerg_tie_line_coordinates.csv")
    write(pd.DataFrame([summary]),out/"Figure4/gerg_sample_statistics.csv")

def flow_tables(results,out):
    folder=results/"flow/primary"
    for name in ("pointwise","MAGE_nonlinear_steps","PR_nonlinear_steps"):
        copy(folder/(name+".csv"),out/"Figure5"/(name+".csv"))
    pr=json.loads((folder/"pr_solver_summary.json").read_text())
    mage=json.loads((folder/"mage_solver_summary.json").read_text())
    keys=[("MAGE nested flashes",mage["online_local_flash_calls"]),
          ("PR residual flash requests",pr["online_local_flash_requests_in_global_residual"]),
          ("PR executed flashes",pr["online_executed_local_flash_calls_with_exact_cache"]),
          ("MAGE branch evaluations",mage["online_MAGE_branch_state_evaluations"]),
          ("PR EOS evaluations",pr["online_PR_EOS_evaluations"])]
    write(pd.DataFrame(keys,columns=["operation","count"]),out/"Figure5/operation_counts.csv")
    d=pd.read_csv(folder/"pointwise.csv")
    d["composition_abs_error"]=d[["z_CH4_abs_error","z_CO2_abs_error","z_nC4_abs_error"]].max(axis=1)
    fields=["P_relative_error","composition_abs_error","S_abs_error"]
    table=d.groupby(["accepted_step","time_s_pr","stage_pr"],sort=False)[fields].max().reset_index()
    write(table.rename(columns={"time_s_pr":"time_s","stage_pr":"stage"}),out/"Supplementary_Figure_1/maximum_errors.csv")

def build(results,out):
    import figure_tables
    import lle_bound
    work=out/"controls"
    work.mkdir(parents=True,exist_ok=True)
    figure_tables.build(out, results)
    subprocess.run([sys.executable,"-B",str(ROOT/"binary_reference_grid.py"),str(ROOT),
                    "--output",str(out/"Figure2/coexistence_reference_grid.csv")],check=True)
    subprocess.run([sys.executable,"-B",str(ROOT/"support_study.py"),"--out",str(work)],check=True)
    lle_bound.run(work)
    for case,fig,name in [("binary","Figure2","binary_classification"),("noniso","Figure3","noniso_classification"),
                          ("lle","Figure4","lle_classification")]:
        copy(results/case/"confirmation/pointwise.csv",out/fig/(name+".csv"))
    copy(results/"noniso/confirmation/coexistence.csv",out/"Figure3/coexistence_grid.csv")
    for src,dst in [("binary_support_counts.csv","SupportCount/support_counts_and_smoothing.csv"),
                    ("noniso_distances.csv","Supplementary_Note_3/support_distances.csv"),
                    ("lle_line_bound.csv","Supplementary_Note_2/lle_error_bound.csv")]:
        copy(work/src,out/dst)
    g=pd.read_csv(out/"Figure3/coexistence_grid.csv")
    probes=g[["T","P_Pa"]].to_numpy()
    inside=[]
    with np.load(results/"noniso/supports.npz") as support:
        for j in range(2):
            eta=support["eta"+str(j)][:,0]
            native=np.column_stack((-1/(R*eta),-support["phi"+str(j)]/eta))
            inside.append(int((Delaunay(native/native.std(0)).find_simplex(probes/native.std(0))>=0).sum()))
    payload={"N":len(g),"T_P_convex_hull_inside_by_branch":inside}
    (out/"Supplementary_Note_3/temperature_pressure_hull.json").write_text(json.dumps(payload,indent=2))
    x=np.linspace(.003,.997,700)
    def energy(z):
        return z*np.log(z)+(1-z)*np.log(1-z)+3*z*(1-z)
    write(pd.DataFrame(dict(composition_x=x,reduced_free_energy=energy(x)-energy(XBIN))),out/"Figure4/lle_free_energy.csv")
    # Preserve the experimental measurements used in the timing summaries.
    for filename in ("model_parameters.csv","Supplementary_Note_6/component_constants.csv",
                     "Supplementary_Note_6/verified_benchmark.json","FlowTiming/flow_timing.csv",
                     "FlowTiming/smoothing_sensitivity.csv","FlowTiming/first_use_complete.json",
                     "FlowTiming/first_use_prefix.json"):
        copy(ROOT/"figure_data"/filename,out/filename)
    gerg_tables(results,out)
    flow_tables(results,out)

    import audit_branches
    audit_branches.run(results, work/"branches")
    copy(work/"branches/component_errors.csv",out/"Supplementary_Note_3/concentration_errors.csv")
    copy(work/"branches/branch_summary.csv",out/"Supplementary_Note_3/branch_summary.csv")
    copy(work/"lle_removal.json",out/"Supplementary_Note_8/lle_removal.json")
    for name in ("paper", "confirmation", "mixed"):
        copy(results/"brine"/name/"pointwise.csv", out/"Supplementary_Note_5_1"/f"brine_{name}.csv")
    copy(results/"six/confirmation/pointwise.csv",out/"Supplementary_Note_6/six_component.csv")
    copy(results/"embedding/summary.csv",out/"Supplementary_Note_7/dimension_control.csv")
    for schedule, section in (("primary","Figure5"), ("alternate","Supplementary_Note_5_2")):
        folder = results/"flow"/schedule
        for entry in folder.iterdir():
            if entry.suffix in (".csv",".json"):
                copy(entry, out/section/entry.name)
        for method in ("mage","pr"):
            copy(folder/f"{method}_phase_events.csv",out/"Supplementary_Figure_1"/f"{schedule}_{method}_events.csv")
    primary = pd.read_csv(results/"flow/primary/pointwise.csv")
    mae_p = (primary.P_MPa_mage-primary.P_MPa_pr).abs().mean()*1e6
    mae_z = primary[["z_CH4_abs_error","z_CO2_abs_error","z_nC4_abs_error"]].to_numpy().mean()
    write(pd.DataFrame([dict(scale_multiplier=1.0,cell_time_states=len(primary),pressure_MAE_Pa=mae_p,
                             overall_composition_MAE=mae_z,saturation_MAE=primary.S_abs_error.mean())]),
          out/"FlowTiming/selected_scale_accuracy.csv")
    copy(ROOT/"reference_gerg/data/random.npz",out/"Figure4/gerg_feeds.npz")
    copy(ROOT/"models/gerg/online.npz",out/"Figure4/gerg_supports.npz")
    copy(results/"gerg/random/summary.json",out/"Figure4/gerg_metrics.json")
    gerg_data = str(out/"Figure4")
    subprocess.run([sys.executable, "-B", str(ROOT/"gerg_sampling_check.py"), "--data", gerg_data], check=True)
    for filename in ("gerg_partition_diagnostic.py", "gerg_equilibrium_conditioning.py"):
        subprocess.run([sys.executable, "-B", str(ROOT/filename), "--data", gerg_data, "--out", gerg_data], check=True)
    subprocess.run([sys.executable,"-B",str(ROOT/"pr_equilibrium_checks.py"),"--results",str(results/"flow"),
                    "--out",str(out/"Figure5")],check=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    with threadpool_limits(1):
        build(args.results.resolve(),args.out.resolve())

