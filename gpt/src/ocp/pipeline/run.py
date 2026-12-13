"""Reproducible offline workflow. Run from a source checkout."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['all','P0','P1','P2','P3','P4','P5','examples','qc','charts','sensitivity'])
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if args.workers<1:
        parser.error('workers must be positive')
    root=Path(__file__).resolve().parents[3]
    if not (root/'scripts/01_ingest.py').is_file():
        parser.error('install this checkout in editable mode')
    os.chdir(root)
    for folder in ('reports','results/grid','results/scores','data/interim','configs/case_lists','charts'):
        Path(folder).mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,MPLCONFIGDIR=str(root/'.mpl'),XDG_CACHE_HOME=str(root/'.mpl'),
             OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1')
    def call(*argv):
        start=time.perf_counter()
        print(' '.join(argv),flush=True)
        subprocess.run([sys.executable,*argv],check=True,env=env)
        usage=resource.getrusage(resource.RUSAGE_CHILDREN)
        with open('reports/timing.jsonl','a') as log:
            print(json.dumps(dict(command=argv,seconds=time.perf_counter()-start,platform=sys.platform,
                                  child_peak_rss_high_water=usage.ru_maxrss)),file=log)
    def script(n,*args):
        path,=Path('scripts').glob(f'{n:02d}_*.py')
        call(str(path),*args)
    if args.stage in ('P0','all'):
        for n in (1,2,11,13): script(n)
    if args.stage in ('P1','all'):
        script(4)
        call('-m','pytest','-q','tests/test_archive.py')
    if args.stage in ('P2','all'):
        call('-m','pytest','-q','tests/test_core.py')
    if args.stage in ('P3','all'):
        for stage in ('A1','AT','A'):
            script(3,stage,'--workers',str(args.workers))
        script(3,'A','--workers',str(args.workers),'--target','G2','--methods','M1','M2','M5','M6')
        script(5)
    if args.stage in ('P4','all'):
        for n in (6,7,8): script(n)
    if args.stage in ('all','P5','examples'):
        script(9,'--workers',str(args.workers),*(['--examples'] if args.stage=='examples' else []))
    if args.stage in ('all','P5','qc'): script(10)
    if args.stage in ('all','P5','charts'): script(12)
    if args.stage in ('all','sensitivity'): script(14)

if __name__=='__main__':
    main()
