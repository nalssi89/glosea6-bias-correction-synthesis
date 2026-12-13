import sys
from ocp.pipeline.cli import run
from ocp.pipeline import default_obs
config=sys.argv[1] if len(sys.argv)>1 else 'configs/experiment.yaml'
for init in ['20220829','20240819','20260209','20260406','20260727']:
    for target in ['land','kma62']:
        run(init,'data/interim',default_obs(),config,'results/grid/'+init+('/kma62' if target=='kma62' else ''),target=target)
