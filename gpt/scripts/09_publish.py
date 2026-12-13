import argparse
from ocp.pipeline.deploy import publish_all
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--examples',action='store_true')
    publish_all(**vars(parser.parse_args()))
