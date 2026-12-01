"""Compute the numerical supplementary tables from model parameters and observations."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def build(data, output):
    output.mkdir(parents=True, exist_ok=True)

    def table(path):
        return pd.read_csv(data/path, float_precision="round_trip")

    def save(number, frame):
        frame.to_csv(output/f"Table_{number:02}.csv", index=False)

    t = table("Supplementary_Note_2/lle_error_bound.csv")
    save(2,t.loc[t.branch.eq(0), ["M","delta_max","smoothing_bound","potential_bound","max_measured"]])
    rows = []
    for case in table("model_parameters.csv").itertuples():
        model = ROOT/"models"/case.case
        if case.case == "embedding":
            model = model/"dim2"
        selection = json.loads((model/"selection.json").read_text())
        rows.append(dict(system=case.case, library="/".join(map(str,selection["library_counts"])),
                         selected=f"{case.branch_0}/{case.branch_1}", tau_0=case.tau_0,
                         tau_1=case.tau_1, shared_offset=case.shared_offset,
                         gap_tolerance=selection["gap_tolerance"]))
    save(3,pd.DataFrame(rows))
    save(4,table("SupportCount/support_counts_and_smoothing.csv")[[
        "total","branch0","branch1","x_MAE","y_MAE","mean_abs_deficit_difference","mean_abs_competition_gap_Pa"]])
    coords = table("Figure3/coexistence_grid.csv")
    branches = table("Figure3/noniso_branch_errors.csv")
    rows = []
    for phase, col in [("liquid","x"),("vapor","y")]:
        phase_data = branches[branches.branch==phase]
        series = {"endpoint":abs(coords[col+"_MAGE"]-coords[col+"_reference"]),
                  "relative_potential":phase_data.phi_relative_error,
                  "relative_density_vector":phase_data.concentration_relative_error,
                  "molar_energy_kJ_mol":phase_data.energy_absolute_error_J_mol/1000}
        for observable, values in series.items():
            rows.append(dict(phase=phase, observable=observable, states=len(values),
                             mean=values.mean(), p95=values.quantile(.95), maximum=values.max()))
    save(5,pd.DataFrame(rows))
    t = table("Supplementary_Note_3/concentration_errors.csv").query("case=='flow'")
    by_phase = t.pivot(index="branch",columns="component_index",values="MAE")
    by_phase.columns = ["CH4_MAE","CO2_MAE","nC4_MAE"]
    v = table("Supplementary_Note_3/branch_summary.csv").query("case=='flow'").set_index("branch")
    by_phase.insert(0,"relative_vector_mean",v.concentration_rel_mean)
    save(6,by_phase.rename(index={0:"liquid",1:"vapor"}).reset_index())
    two = table("Figure4/gerg_random.csv").query("reference_class=='two-phase'")
    worst = two.loc[two.beta_absolute_error.idxmax()]
    partition, endpoints = [], []
    for component in ("CO2","CH4","nC4"):
        row, tie = dict(component=component), dict(component=component,feed=worst["z_"+component])
        for phase in ("liquid","vapor"):
            err = two[f"{phase}_absolute_error_{component}"]
            row[phase+"_mean"],row[phase+"_max"] = err.mean(),err.max()
            for method in ("reference","mage"):
                field=f"{method}_{phase}"
                tie[field]=worst[field+"_"+component]
        partition.append(row)
        endpoints.append(tie)
    save(7,pd.DataFrame(partition))
    save(8,pd.DataFrame(endpoints))
    ev = table("Figure5/pr_phase_events.csv")
    ev["time_h"] = ev.time_s/3600
    save(9,ev[["cell","from_phase","to_phase","accepted_step","time_h"]].sort_values(["cell","accepted_step"]))
    pr = table("Figure5/accepted_PR_equilibrium_checks.csv").set_index("first_injection_s")
    rows = []
    for period, name in ((12000,"Figure5"),(8000,"Supplementary_Note_5_2")):
        pointwise=table(name+"/pointwise.csv")
        events=table(name+"/pr_phase_events.csv")
        mage_events=table(name+"/mage_phase_events.csv")
        ids=["accepted_step","cell","from_phase","to_phase"]
        assert events[ids].equals(mage_events[ids])
        zerr=pointwise[["z_CH4_abs_error","z_CO2_abs_error","z_nC4_abs_error"]].to_numpy()
        row=dict(first_injection_s=period, accepted_steps=pointwise.accepted_step.nunique(),
                 cell_time_states=len(pointwise), matching_labels=int(pointwise.phase_match.sum()),
                 matching_events=len(events), mean_pressure_error=pointwise.P_relative_error.mean(),
                 mean_component_error=zerr.mean(),max_component_error=zerr.max(),mean_saturation_error=pointwise.S_abs_error.mean())
        for method in ("mage","pr"):
            row[method+"_max_scaled_residual"]=pointwise["residual_max_"+method].max()
            row[method+"_max_relative_mass_imbalance"]=table(name+"/"+method+"_mass_balance.csv").relative_balance_error.max()
            stats=json.loads((data/name/(method+"_solver_summary.json")).read_text())
            if method=="pr":
                row["executed_PR_flashes"]=stats["online_executed_local_flash_calls_with_exact_cache"]
            else:
                row["MAGE_branch_evaluations"]=stats["online_MAGE_branch_state_evaluations"]
        row.update({field: pr.at[period, field] for field in pr.columns})
        rows.append(row)
    save(10,pd.DataFrame(rows))
    rows=[]
    for name in ("paper","confirmation","mixed"):
        d=table(f"Supplementary_Note_5_1/brine_{name}.csv")
        two=d[d.reference_label=="two"]
        rows.append(dict(sample=name,tie_lines=d.mother.nunique(),feeds=len(d),matches=int(d.phase_match.sum()),
                         beta_MAE=(two.predicted_beta-two.reference_beta).abs().mean(),
                         liquid_H2_MAE=(two.liquid_H2-two.reference_liquid_H2).abs().mean(),
                         max_pressure_residual_Pa=d.residual_pressure_Pa.abs().max()))
    save(11,pd.DataFrame(rows))
    save(12,table("Supplementary_Note_6/component_constants.csv"))
    b=json.loads((data/"Supplementary_Note_6/verified_benchmark.json").read_text())
    times=b["five_repeats_us_per_query"]
    timing_rows = []
    for method in ("MAGE_direct", "PR_analytic_cold", "PR_analytic_warm", "PR_fd_cold", "PR_fd_warm"):
        repeats = times[method]
        timing_rows.append(dict(method=method, median_us=np.median(repeats), min_us=min(repeats), max_us=max(repeats)))
    save(13, pd.DataFrame(timing_rows))
    d=table("Supplementary_Note_7/dimension_control.csv")
    save(14,d[["dim","phase","phi_MAE","gradient_rel_mean"]])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"figure_data")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    build(args.data,args.out)

