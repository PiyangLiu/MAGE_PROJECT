"""Independent noncritical six-component GRAND-canonical PR--MAGE benchmark.

Both compiled C++ methods receive exactly the same six chemical potentials and
return both PR phase pressures, twelve component densities, two Z values and
the stable-phase label.
"""
from __future__ import annotations
import argparse, ctypes, json, os, platform, statistics, subprocess, time
from pathlib import Path
import numpy as np
import pandas as pd
from pr_six import N,NAMES,R,T

HERE=Path(__file__).resolve().parent
ROOT = HERE.parents[2]
def compile_kernels(output, compiler):
    suffix = '.dll' if os.name == 'nt' else '.so'
    paths = {}
    for key, src, flags in [('pr', 'pr_six.cpp', []), ('pr_analytic', 'pr_six.cpp', ['-DANALYTIC_JAC']), ('mage', 'mage_six.cpp', [])]:
        dest = output / ('lib' + key + suffix)
        command = [*compiler, '-O3', '-std=c++17', '-shared', '-fPIC', *flags, str(HERE/src), '-o', str(dest)]
        subprocess.run(command, check=True)
        paths[key] = dest
    return paths
DP=ctypes.POINTER(ctypes.c_double);IP=ctypes.POINTER(ctypes.c_int)
def dptr(a):return a.ctypes.data_as(DP)
def iptr(a):return a.ctypes.data_as(IP)

class CompiledPR:
    def __init__(self,path):
        f=ctypes.CDLL(str(path)).pr_six_batch
        f.argtypes=[ctypes.c_int,DP,DP,IP,IP,ctypes.c_int];f.restype=ctypes.c_int
        self.f=f

    def __call__(self,eta,warm):
        n=len(eta);out=np.empty((n,18));iters=np.empty((n,2),dtype=np.int32)
        eos=np.empty((n,2),dtype=np.int32)
        failure=self.f(n,dptr(eta),dptr(out),iptr(iters),iptr(eos),int(warm))
        if failure:raise RuntimeError(f'Compiled PR failed at zero-based query {failure-1}')
        return out,iters,eos

class CompiledMAGE:
    def __init__(self,path):
        with np.load(ROOT/'models/six/supports.npz') as model:
            self.X = np.stack([model['eta0'], model['eta1']])
            self.G = np.stack([model['q0'], model['q1']])
            self.F = np.stack([model['phi0'], model['phi1']]) + model['shared_offset']
            if model['tau'][0] != model['tau'][1]:
                raise ValueError('Kernel requires equal smoothing scales')
            self.tau = float(model['tau'][0])
        self.M = self.F.shape[1]
        self.center = np.zeros((2,N))
        self.scale = np.ones((2,N))
        self.pscale = 1.
        self.intercepts = np.ascontiguousarray(self.F-np.einsum('pmi,pmi->pm',self.G,self.X))
        f = ctypes.CDLL(str(path)).mage_six_batch
        f.argtypes=[ctypes.c_int,ctypes.c_int,DP,DP,DP,DP,DP,DP,
                    ctypes.c_double,ctypes.c_double,ctypes.c_double,DP]
        f.restype=ctypes.c_int;self.f=f

    def __call__(self,eta):
        n=len(eta);out=np.empty((n,18))
        rc=self.f(n,self.M,dptr(eta),dptr(self.center),dptr(self.scale),
                  dptr(self.X),dptr(self.intercepts),dptr(self.G),
                  self.tau,self.pscale,R*T,dptr(out))
        if rc:raise RuntimeError('Compiled MAGE failure')
        return out


def error(actual,ref):
    pe=np.abs(actual[:,:2]-ref[:,:2])/ref[:,:2]
    qe=np.abs(actual[:,2:14]-ref[:,2:14])/np.maximum(np.abs(ref[:,2:14]),1e-9)
    ze=np.abs(actual[:,14:16]-ref[:,14:16])
    return {'pressure_relative_mean':float(pe.mean()),'pressure_relative_max':float(pe.max()),
            'component_density_relative_mean':float(qe.mean()),
            'component_density_relative_max':float(qe.max()),
            'compressibility_Z_absolute_max':float(ze.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--compiler', nargs='+', default=['c++'])
    args = parser.parse_args()
    RESULTS = args.out.resolve()
    RESULTS.mkdir(parents=True, exist_ok=True)
    paths = compile_kernels(RESULTS, args.compiler)
    # This confirmatory stream is independent of candidate and validation data.
    with np.load(HERE/'data'/'confirmatory.npz') as d:
        test={k:d[k] for k in d.files}
    eta=np.ascontiguousarray(test['eta'],dtype=np.float64);n=len(eta)
    ref=np.zeros((n,18),float)
    for ph,p in [('liquid',0),('vapor',1)]:
        ref[:,p]=test[f'P_{ph}']
        ref[:,2+p*N:2+(p+1)*N]=test[f'q_{ph}']
        ref[:,14+p]=test[f'Z_{ph}']
    ref[:,16]=test['phase']
    pr=CompiledPR(paths['pr']);pr_ad=CompiledPR(paths['pr_analytic']);mage=CompiledMAGE(paths['mage'])
    pw,iters,eos=pr(eta,True);pc,ic,ec=pr(eta,False)
    pa,ai,ae=pr_ad(eta,True);pac,aic,aec=pr_ad(eta,False)
    mm=mage(eta)
    count={'PR_warm':int(np.count_nonzero(pw[:,16]==ref[:,16])),
           'PR_cold':int(np.count_nonzero(pc[:,16]==ref[:,16])),
           'PR_analytic_warm':int(np.count_nonzero(pa[:,16]==ref[:,16])),
           'PR_analytic_cold':int(np.count_nonzero(pac[:,16]==ref[:,16])),
           'MAGE':int(np.count_nonzero(mm[:,16]==ref[:,16]))}
    if any(v!=n for v in count.values()):
        raise AssertionError(f'100% phase classification requirement failed: {count}')
    perr=error(pw,ref);cerr=error(pc,ref)
    aerr=error(pa,ref);acerr=error(pac,ref)
    merr=error(mm,ref)
    if max(perr['pressure_relative_max'],cerr['pressure_relative_max'],
           aerr['pressure_relative_max'],acerr['pressure_relative_max'])>1e-8:
        raise AssertionError('Compiled PR failed independent reference EOS audit')
    if max(perr['component_density_relative_max'],aerr['component_density_relative_max'])>1e-8:
        raise AssertionError('Compiled PR composition/density parity failed')
    # Cross-check both compiled branches against the full NumPy log-sum-exp.
    for ph in (0,1):
        planes = eta @ mage.G[ph].T + mage.intercepts[ph]
        top = planes.max(axis=1)
        weights = np.exp((planes-top[:,None])/mage.tau)
        pressure = (top + mage.tau*np.log(weights.mean(axis=1)))*R*T
        density = (weights/weights.sum(axis=1)[:,None]) @ mage.G[ph]
        np.testing.assert_allclose(mm[:,ph], pressure, rtol=1e-12)
        np.testing.assert_allclose(mm[:,2+ph*N:2+(ph+1)*N], density, rtol=1e-10)
    for _ in range(7):pr(eta,True);pr(eta,False);pr_ad(eta,True);pr_ad(eta,False);mage(eta)
    methods={'PR_analytic_warm':lambda:pr_ad(eta,True),
             'PR_analytic_cold':lambda:pr_ad(eta,False),
             'PR_fd_warm':lambda:pr(eta,True),
             'PR_fd_cold':lambda:pr(eta,False),
             'MAGE_direct':lambda:mage(eta)}
    times={k:[] for k in methods}
    batches=30
    for rep in range(5):
        names=list(methods) if rep%2==0 else list(methods)[::-1]
        for name in names:
            start=time.perf_counter()
            for _ in range(batches):methods[name]()
            times[name].append((time.perf_counter()-start)/(batches*n)*1e6)
        print(f'run {rep+1}: analytic PR {times["PR_analytic_warm"][-1]:.2f} us, '
              f'FD PR {times["PR_fd_warm"][-1]:.2f} us, '
              f'MAGE {times["MAGE_direct"][-1]:.2f} us',flush=True)
    median={k:float(statistics.median(v)) for k,v in times.items()}
    fastest=min(median[k] for k in median if k.startswith('PR_'))
    report={'benchmark':'six-component 300 K noncritical grand-canonical PR EOS inversion',
        'components':list(NAMES),'N':N,'n_heldout':n,'phase_agreement_counts':count,
        'reference_stable_liquid_count':int((ref[:,16]==0).sum()),
        'reference_stable_vapor_count':int((ref[:,16]==1).sum()),
        'min_absolute_phase_pressure_margin_MPa':float(np.min(np.abs(ref[:,1]-ref[:,0]))/1e6),
        'liquid_Z_range':[float(ref[:,14].min()),float(ref[:,14].max())],
        'vapor_Z_range':[float(ref[:,15].min()),float(ref[:,15].max())],
        'PR_warm_vs_independent_Python_reference':perr,
        'PR_cold_vs_independent_Python_reference':cerr,
        'PR_analytic_warm_vs_Python_reference':aerr,
        'PR_analytic_cold_vs_Python_reference':acerr,
        'MAGE_vs_independent_Python_PR_reference':merr,
        'PR_max_chemical_potential_residual':float(np.max(pa[:,17])),
        'PR_analytic_total_Newton_steps_per_query':{'median':float(np.median(ai.sum(axis=1))),
            'min':int(ai.sum(axis=1).min()),'max':int(ai.sum(axis=1).max())},
        'PR_analytic_total_EOS_evaluations_per_query':{'median':float(np.median(ae.sum(axis=1))),
            'min':int(ae.sum(axis=1).min()),'max':int(ae.sum(axis=1).max())},
        'PR_fd_total_EOS_evaluations_per_query':{'median':float(np.median(eos.sum(axis=1))),
            'min':int(eos.sum(axis=1).min()),'max':int(eos.sum(axis=1).max())},
        'PR_analytic_cold_EOS_evaluations_median':float(np.median(aec.sum(axis=1))),
        'MAGE_supports_per_phase':mage.M,
        'five_repeats_us_per_query':times,'median_us_per_query':median,
        'speedup_MAGE_vs_fastest_PR':fastest/median['MAGE_direct'],
        'host':platform.platform(), 'processor':platform.processor(),
        'compiler':subprocess.check_output([*args.compiler,'--version'],text=True).splitlines()[0],
        'batches_per_repeat':batches, 'warmup_passes_per_method':7,
        'query_domain':'two-parameter noncritical chemical-potential manifold at 300 K'}
    (RESULTS/'verified_benchmark.json').write_text(json.dumps(report,indent=2))
    cols={'eta_'+name:eta[:,i] for i,name in enumerate(NAMES)}
    cols.update({'reference_phase':ref[:,16].astype(int),'PR_phase':pa[:,16].astype(int),
                 'MAGE_phase':mm[:,16].astype(int),
                 'PR_newton_evals':ai.sum(axis=1),'PR_EOS_evals':ae.sum(axis=1)})
    for j,ph in enumerate(('liquid','vapor')):
        cols[f'{ph}_P_PR_MPa']=pa[:,j]/1e6
        cols[f'{ph}_P_MAGE_MPa']=mm[:,j]/1e6
        cols[f'{ph}_P_reference_MPa']=ref[:,j]/1e6
        cols[f'{ph}_Z_reference']=ref[:,14+j]
    pd.DataFrame(cols).to_csv(RESULTS/'heldout_all_states.csv',index=False)
    print(json.dumps({k:report[k] for k in ('phase_agreement_counts',
        'MAGE_vs_independent_Python_PR_reference','PR_analytic_total_EOS_evaluations_per_query',
        'median_us_per_query','speedup_MAGE_vs_fastest_PR')},indent=2))

if __name__=='__main__':main()
