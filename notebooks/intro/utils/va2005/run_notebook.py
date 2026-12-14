"""Execute the CNT Vogels-Abbott notebook with the current Python environment."""
from pathlib import Path
import argparse
import os
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timeout',type=int,default=3600,help='Maximum seconds per code cell')
    parser.add_argument('--stdp',action='store_true',help='Execute the STDP pathway-learning notebook')
    args=parser.parse_args()
    repo=next(p for p in Path(__file__).resolve().parents if (p/'cnt_paths.py').is_file())
    if str(repo) not in sys.path:
        sys.path.insert(0,str(repo))
    from cnt_paths import INTRO_DIR, OUTPUTS_DIR
    notebook_name=('STDP_Pathway_Learning_Brian2.ipynb' if args.stdp
                   else 'Vogels_Abbott_2005_Brian2.ipynb')
    path=INTRO_DIR/'Balance Network Theory'/notebook_name
    output=OUTPUTS_DIR/('stdp_pathway_learning' if args.stdp else 'vogels_abbott_2005')
    for key,subdir in [('JUPYTER_RUNTIME_DIR','jupyter'),('IPYTHONDIR','ipython'),('MPLCONFIGDIR','matplotlib')]:
        location=output/'_runtime'/subdir
        location.mkdir(parents=True,exist_ok=True)
        os.environ[key]=str(location)
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    nb=nbformat.read(path,as_version=4)
    km=KernelManager(kernel_name='python3')
    km.kernel_spec.argv[0]=sys.executable
    def progress(cell,cell_index,**kwargs):
        print(f'Executing cell {cell_index+1}/{len(nb.cells)}',flush=True)
    client=NotebookClient(nb,km=km,timeout=args.timeout,
                          resources={'metadata':{'path':str(path.parent)}},
                          on_cell_start=progress,record_timing=True)
    started=time.perf_counter()
    try:
        client.execute()
    finally:
        nbformat.write(nb,path)
    print(f'Completed in {time.perf_counter()-started:.1f} seconds',flush=True)


if __name__=='__main__':
    main()
