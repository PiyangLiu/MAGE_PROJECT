"""Rebuild the native GERG candidate library from the supplied warm-start library and calibration data."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent

def main(out):
    out=out.resolve()
    src=ROOT/'inputs'
    subprocess.run([sys.executable,'-B',str(ROOT/'gerg_candidates.py'),
                    str(src/'initial_candidates.npz'),str(out),'--population',str(src/'population'),
                    '--fine',str(src/'upper_endpoints'),'--rounds','1','--probes','70000'],
                   cwd=ROOT,check=True)
    with np.load(out/'supports.npz') as candidate,np.load(ROOT.parent/'libraries/gerg.npz') as expected:
        checks={}
        for k,ph in enumerate(('liquid','vapor')):
            for field in ('phi','eta','q'):
                checks[ph+'_'+field]=bool(np.array_equal(expected[field+str(k)],candidate[ph+'_'+field]))
            checks['tau_'+ph]=bool(expected['tau'][k]==candidate['tau_'+ph])
        checks['shared_offset']=bool(expected['shared_offset']==candidate['shared_offset'])
    (out/'candidate_verification.json').write_text(json.dumps(checks,indent=2))
    if not all(checks.values()):
        raise RuntimeError('Candidate fields differ; see candidate_verification.json in the output')
    print('All candidate arrays reproduce exactly.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    main(parser.parse_args().output)
