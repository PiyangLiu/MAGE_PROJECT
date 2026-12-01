"""Audit local PR flashes at the archived accepted cell states of the two schedules."""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import xlogy
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
GRID_DIVISIONS = 100
COMPONENTS = ("CH4", "CO2", "nC4")
STABILITY_TOL = 1e-8  # In units of RT per mole.


def mesh(n):
    ij = np.array([(i,j) for i in range(n+1) for j in range(n+1-i)])
    return ij, np.column_stack([ij, n-ij.sum(axis=1)]) / n


class TPDSearch:
    """Grid evaluation of all admissible roots, followed by multistart stationary searches."""
    def __init__(self, eos, gas_constant, temperature):
        self.eos = eos
        self.rt = gas_constant * temperature
        self.ij, self.grid = mesh(GRID_DIVISIONS)
        self.coarse = mesh(8)[1]

    def coefficients(self, w, pressure):
        am = np.einsum("ij,jk,ik->i", w, self.eos.aij, w)
        bm = w @ self.eos.bi
        a = am * pressure / self.rt**2
        b = bm * pressure / self.rt
        u, v, s = b-1, a-3*b*b-2*b, -(a*b-b*b-b**3)
        p, q = v-u*u/3, (2*u**3/27-u*v/3+s)
        disc = (q/2)**2 + (p/3)**3
        z = np.full((len(w), 3), np.nan)
        one = disc > 0
        sd = np.sqrt(disc[one])
        lo, hi = -q[one]/2-sd, -q[one]/2+sd
        # Use the larger-magnitude cube root and the known product of the two.
        c = np.cbrt(np.where(abs(lo)>abs(hi), lo, hi))
        z[one,0] = c - np.divide(p[one], 3*c, out=np.zeros_like(c), where=c!=0) - u[one]/3
        many = ~one
        if many.any():
            scale = np.sqrt(np.maximum(0, -p[many]/3))
            angle = np.arccos(np.clip(np.divide(-q[many], 2*scale**3,
                                out=np.zeros_like(scale), where=scale!=0), -1, 1)) / 3
            z[many] = 2*scale[:,None]*np.cos(angle[:,None]+np.arange(3)*2*np.pi/3)-u[many,None]/3
        z[z<=b[:,None]] = np.nan
        return am, bm, a, b, z

    def grid_energy(self, pressure):
        w = self.grid
        _, _, a, b, z = self.coefficients(w, pressure)
        k = np.sqrt(2.)
        lr = np.log1p(2*k*b[:,None]/(z+(1-k)*b[:,None]))
        g = (xlogy(w,w).sum(axis=1)[:,None] + z-1 - np.log(z-b[:,None])
             - (a/(2*k*b))[:,None]*lr)
        return np.nanmin(g, axis=1)

    def lnphi(self, w, pressure, vapor):
        am, bm, a, b, roots = self.coefficients(w, pressure)
        z = np.where(vapor, np.nanmax(roots,axis=1), np.nanmin(roots,axis=1))
        k = np.sqrt(2.)
        lr = np.log1p(2*k*b/(z+(1-k)*b))
        br = self.eos.bi/bm[:,None]
        return (br*(z-1)[:,None] - np.log(z-b)[:,None]
                - (a*lr/(2*k*b))[:,None]*(2*(w@self.eos.aij)/am[:,None]-br))

    def search(self, pressure, d, extra, grid_energy):
        values = grid_energy - self.grid@d
        n = GRID_DIVISIONS
        board = np.full((n+3,n+3), np.inf)
        i, j = self.ij.T+1
        board[i,j] = values
        low = np.ones(len(i), bool)
        for di,dj in ((1,0),(-1,0),(0,1),(0,-1),(1,-1),(-1,1)):
            low &= values <= board[i+di,j+dj]
        seeds = np.vstack([self.coarse,self.grid[low],extra])
        w = np.tile(seeds,(2,1))
        vapor = np.repeat([False, True],len(seeds))
        w = np.maximum(w,1e-15)
        w /= w.sum(axis=1)[:,None]
        best = values.min()
        for iteration in range(160):
            lp = self.lnphi(w, pressure, vapor)
            trial_tpd = (w*(np.log(w) + lp - d)).sum(axis=1)
            best = min(best,trial_tpd.min())
            arg = d - lp
            nxt = np.exp(arg-arg.max(axis=1)[:,None])
            nxt /= nxt.sum(axis=1)[:,None]
            if np.max(abs(nxt-w)) < 1e-12:
                return float(best)
            w = nxt
        raise ArithmeticError("TPD stationary search did not settle for all starts")


def audit_schedule(name, source, config, gridfile, flash_cls, r, temp):
    with source.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    with gridfile.open(newline="") as handle:
        grid = list(csv.DictReader(handle))
    cfg = json.loads(config.read_text())
    n = cfg["cells"]
    assert len(rows) == n*len(grid) and cfg["temperature_K"] == temp
    p0 = cfg["inlet_pressure_MPa"]*1e6
    p1 = cfg["outlet_pressure_MPa"]*1e6
    dx = cfg["length_m"]/n
    pcells = p0 + (p1-p0)*((np.arange(n)+0.5)*dx)/cfg["length_m"]
    eos = flash_cls()
    last = [eos.flash(p,cfg["initial_composition"])["lnK"] for p in pcells]
    tpd = TPDSearch(eos,r,temp)
    result = []
    for ix, row in enumerate(rows):
        step, j = ix//n+1, ix%n
        assert (int(row["accepted_step"]),int(row["cell"])) == (step,j+1)
        assert float(row["time_s"]) == float(grid[step-1]["time_s"])
        assert row["stage"] == grid[step-1]["stage"]
        pressure = float(row["P_MPa"])*1e6
        z = np.array([float(row["z_"+c]) for c in COMPONENTS])
        before = eos.iterations
        f = eos.flash(pressure,z,last[j])
        it = eos.iterations - before
        last[j] = f["lnK"]
        phase, beta = f["phase"], f["beta"]
        dbeta = abs(beta-float(row["beta_pr"]))
        ds = abs(f["S"]-float(row["S_pr"]))
        assert phase == row["phase_pr"] and max(dbeta,ds)<1e-8
        active = []
        for ph,comp in (("liquid",f["x"]),("vapor",f["y"])):
            if ph == phase or phase == "two":
                _, lp = eos.lnphi(pressure,comp,ph)
                check = tpd.lnphi(comp[None,:],pressure,np.array([ph=="vapor"]))[0]
                assert abs(check-lp).max() < 1e-10
                active.append((comp,np.log(comp)+lp))
        rf = np.nan
        balanced = active[0][0]
        if phase == "two":
            rf = abs(active[0][1]-active[1][1]).max()
            balanced = (1-beta)*f["x"] + beta*f["y"]
        rz = abs(balanced-z).max()
        wilson = (eos.Pc/pressure)*np.exp(5.373*(1+eos.omega)*(1-eos.Tc/temp))
        seeds = np.vstack([z,z*wilson/(z@wilson),(z/wilson)/(z/wilson).sum(),
                           *[comp for comp,_ in active]])
        gs = tpd.grid_energy(pressure)
        mins = [tpd.search(pressure,d,seeds,gs) for _,d in active]
        rec = dict(schedule=name,accepted_step=step,time_s=row["time_s"],cell=j+1,
                   P_MPa=row["P_MPa"],phase=phase,beta=beta,iterations=it,
                   rf=rf,rz=rz,tpd_min=min(mins),delta_archived_beta=dbeta,
                   delta_archived_Sg=ds)
        for key, vv in (("z",z),("x",f["x"]),("y",f["y"])):
            rec.update({key+"_"+c: v for c,v in zip(COMPONENTS,vv)})
        for ph in ("liquid","vapor"):
            rec["tpd_ref_"+ph] = (mins[0 if ph=="liquid" else -1]
                                   if phase in ("two",ph) else np.nan)
        result.append(rec)
    return result


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, help="Flow result directory with primary and alternate subdirectories")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    pool = HERE/"reference_repository/code/flow_inputs/input_pools"
    sys.path.insert(0, str(pool/"ternary_solver_src"))
    from thermo import PengRobinsonFlash, R, T
    args.out.mkdir(parents=True, exist_ok=True)
    summaries, details = [], []
    for name, interval, folder, config, grid in [
        ("primary", 12000, "Figure5", "ternary_benchmark_config.json", "ternary_time_grid.csv"),
        ("alternate", 8000, "Supplementary_Note_5_2", "alternate_schedule/caseC_config.json",
         "alternate_schedule/caseC_time_grid.csv")]:
        states = args.results/name if args.results else HERE/"figure_data"/folder
        with threadpool_limits(1):
            rows = audit_schedule(name, states/"pr_global_states.csv", pool/config, pool/grid, PengRobinsonFlash, R, T)
        two = [r for r in rows if r["phase"] == "two"]
        if not all(math.isfinite(r["tpd_min"]) for r in rows):
            raise ArithmeticError("Non-finite TPD")
        details.extend(rows)
        summaries.append(dict(first_injection_s=interval, accepted_steps=len({r["accepted_step"] for r in rows}),
            cells=len({r["cell"] for r in rows}), accepted_states=len(rows),
            liquid_states=sum(r["phase"]=="liquid" for r in rows), two_phase_states=len(two),
            vapour_states=sum(r["phase"]=="vapor" for r in rows),
            states_reaching_35_iterations=sum(r["iterations"]==35 for r in rows),
            max_flash_iterations=max(r["iterations"] for r in rows),
            max_log_fugacity_residual=max(r["rf"] for r in two),
            max_component_mole_balance_residual=max(r["rz"] for r in two),
            min_dimensionless_TPD_found=min(r["tpd_min"] for r in rows),
            states_below_TPD_threshold=sum(r["tpd_min"] < -STABILITY_TOL for r in rows),
            TPD_threshold=-STABILITY_TOL, trial_compositions=len(mesh(GRID_DIVISIONS)[0])))
    write_rows(args.out/"accepted_PR_equilibrium_checks.csv", summaries)
    write_rows(args.out/"accepted_PR_equilibrium_states.csv", details)


if __name__ == "__main__":
    main()
