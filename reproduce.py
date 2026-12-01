"""Select Massieu tangent planes and reproduce the material-level equilibrium tests."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

for variable in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[variable]='1'
import numpy as np
from threadpoolctl import threadpool_limits
from selector import ROOT
from common_fit import select_common
from embedding_final import run as embedding

CASES=('binary','noniso','lle','gerg','flow','brine','six','embedding')

def compare(archive, output):
    with np.load(archive) as a,np.load(output) as b:
        if set(a)!=set(b) or any(not np.array_equal(a[k],b[k]) for k in a):
            raise ValueError(f'Selected arrays differ from the archived model in {archive}')

def call(script,*args):
    subprocess.run([sys.executable,'-B',str(ROOT/script),*map(str,args)],cwd=ROOT,check=True)

def run(case, folder, selection_only=False):
    out=folder/case
    inp=ROOT/'libraries'/f'{case}.npz'
    expected=ROOT/'models'/case
    if case=='embedding':
        embedding(out,inp)
        for dim in (2,3,5,8,10):
            compare(expected/f'dim{dim}/supports.npz',out/f'dim{dim}/supports.npz')
        return
    geo=ROOT/'reference_gerg/data/geometry.npz' if case=='gerg' else None
    select_common(case,str(inp),out,geo)
    compare(expected/'supports.npz',out/'supports.npz')
    if selection_only:
        return
    if case in ('binary','noniso','lle','six'):
        seed={'binary':22461321,'lle':22461322}.get(case,22461319)
        call('validate.py',case,'--run',folder,'--seed',seed)
    elif case=='brine':
        for flags in [('--name','confirmation','--seed',314927),('--name','mixed','--split','monitor','--side'),('--name','paper')]:
            call('brine_run.py','--run',folder,'--bracket',*flags)
    elif case=='flow':
        call('flow_run.py','export','--run',folder)
        from flow_tolerance import run as solve_flow
        solve_flow(out,out)
    elif case=='gerg':
        with np.load(out/'supports.npz') as a,np.load(expected/'online.npz') as online:
            assert a['shared_offset']==online['shared_offset']
            for k,ph in enumerate(('liquid','vapor')):
                for f in ('eta','phi','q'):
                    assert np.array_equal(a[f+str(k)],online[ph+'_'+f])
                assert a['tau'][k]==online['tau_'+ph]
                w=online[ph+'_support_weights']
                assert np.array_equal(w,np.full(w.size,1./w.size))
        call('reference_gerg/programs/gerg_standalone_validate.py',
             '--model', expected/'online.npz', '--states', ROOT/'reference_gerg/data/random.npz',
             '--recompute-reference', '--output', out/'random', '--validation-role', 'Figure 4 independent sample')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cases',nargs='*',metavar='CASE',help=', '.join(CASES))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--select-only',action='store_true')
    a=p.parse_args()
    folder=a.out.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(1):
        for case in a.cases or CASES:
            if case not in CASES:
                p.error(f'Unknown case {case}')
            if (folder/case).exists():
                p.error(f'Output directory already exists for {case}')
            run(case,folder,a.select_only)
