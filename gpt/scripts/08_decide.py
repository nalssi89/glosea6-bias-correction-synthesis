from ocp.pipeline.decision import decide
if __name__=='__main__':
    decide()
    import runpy
    from pathlib import Path
    runpy.run_path(str(Path(__file__).with_name('15_exploration.py')),run_name='__main__')
