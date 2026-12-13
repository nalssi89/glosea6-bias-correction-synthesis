from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from functools import lru_cache
import json
from ocp.io import sha,require
from ocp.pipeline import default_obs,read_config
from ocp.pipeline.cli import run
from ocp.pipeline.experiments import ROOT,context,list_cases

CONFIG='configs/operational.yaml'
CASES=['20220829','20240819','20260209','20260406','20260727']

@lru_cache(maxsize=1)
def cached():
    return *context(),sha(default_obs())

def issue(init):
    path=Path('results/operational')/init
    run(init,ROOT,default_obs(),CONFIG,path,cache=cached())
    if init in CASES:
        run(init,ROOT,default_obs(),CONFIG,path/'kma62',target='kma62',cache=cached())
    return init

def publish_all(workers=4,examples=False):
    cfg=read_config(CONFIG)
    require(cfg['candidate_sha']==sha('configs/candidate.yaml'),'unexpected candidate')
    stamps=CASES if examples else list_cases()
    with ProcessPoolExecutor(workers) as ex:
        require(list(ex.map(issue,stamps))==stamps,'incomplete publication')
    print(len(stamps),'issues passed')
