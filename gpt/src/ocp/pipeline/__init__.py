from datetime import date
from pathlib import Path
import yaml
from ocp.io import load_cube
from ocp.clim import Observations
from ocp.grid import Grid

def read_config(path):
    return yaml.safe_load(Path(path).read_text())

def year(t):
    return date.fromordinal(int(t)).year

def setup(root,obs_path,init):
    o=Observations(obs_path)
    g=Grid(o,load_cube(root,init,'t15m','week'))
    return o,g

def default_obs():
    path,=Path('../ERA5_ASOS').glob('*.nc')
    return path
