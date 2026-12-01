import argparse
from cases import setup,CONFIG
from selector import ROOT,select
from threadpoolctl import threadpool_limits
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('case',choices=CONFIG)
    parser.add_argument('--out',default='generated')
    args=parser.parse_args()
    threadpool_limits(1)
    libs,cal,tune=setup(args.case)
    models,taus=select(libs,cal,tune,CONFIG[args.case],ROOT/args.out/args.case)
    print(args.case,[len(m.phi) for m in models],taus,flush=True)
