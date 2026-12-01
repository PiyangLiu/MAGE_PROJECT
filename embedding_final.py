"""Select and check the SI isometry control in all five ambient dimensions."""
import argparse,importlib.util,sys
import numpy as np
import pandas as pd
from cases import CODE,npz
from common_fit import select_common
from selector import ROOT,fields,Library
from threadpoolctl import threadpool_limits

def run(out,source):
    path=CODE/'supplementary_note7_embedding'
    old=sys.modules.get('mage_core')
    def module(name,file):
        spec=importlib.util.spec_from_file_location(name,path/file)
        m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
    module('mage_core','mage_core.py');src=module('paper_embedding','pr_embedding.py')
    sys.modules['mage_core']=old
    data=npz(source);baseline=None;rows=[]
    out.mkdir(parents=True,exist_ok=False)
    for n in [2,3,5,8,10]:
        Q=src.orthogonal_embedding(n)
        raw=dict(data)
        for k in (0,1):
            raw[f'eta{k}']=np.round(data[f'eta{k}']@Q.T@Q,12)
            raw[f'q{k}']=np.round(data[f'q{k}']@Q.T@Q,9)
        candidate=out/f'library_{n}.npz';np.savez_compressed(candidate,**raw)
        md=out/f'dim{n}';select_common('embedding',str(candidate),md)
        a=npz(md/'supports.npz');ids=[a[f'index{k}'] for k in (0,1)]
        if baseline is None:baseline=ids
        for k,(phase,seed) in enumerate([('liquid',202610),('vapour',202611)]):
            test=src.sample_phase(phase,460,280,400,seed)[2];e,f,g,_=test
            m=Library(a[f'eta{k}']@Q.T,a[f'phi{k}'],a[f'q{k}']@Q.T,np.ones(len(ids[k]),bool))
            p,der=fields(m,e@Q.T,a['tau'][k])
            detail=pd.DataFrame(dict(reference_phi=f,predicted_phi=p,gradient_relative_error=np.linalg.norm(der@Q-g,axis=1)/np.linalg.norm(g,axis=1)))
            detail.to_csv(md/f'branch_{k}.csv',index=False)
            rows.append(dict(dim=n,phase=phase,identical_indices=np.array_equal(ids[k],baseline[k]),supports=len(ids[k]),samples=len(e),phi_MAE=np.mean(abs(p-f)),gradient_rel_mean=detail.gradient_relative_error.mean()))
    result=pd.DataFrame(rows);result.to_csv(out/'summary.csv',index=False);print(result.to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='embedding_final');p.add_argument('--source',default='libraries/embedding.npz')
    a=p.parse_args();threadpool_limits(1);run(ROOT/a.out,ROOT/a.source)
