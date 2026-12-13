import argparse
from ocp.pipeline.experiments import run_folds
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['A1','A','AT'])
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--methods',nargs='+')
    parser.add_argument('--target',default='land',choices=['land','G2'])
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    run_folds(args.stage,args.workers,args.methods,args.target,args.limit)
