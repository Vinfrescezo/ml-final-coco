"""Optional CuPy in an isolated local folder. No global package or PATH changes."""
import os
from pathlib import Path
import sys
import numpy as np
DLL_DIRS = []
def backend(which):
    if which=="cpu":
        return np
    here = Path(__file__).resolve().parent
    if (here/'_gpu').is_dir():
        sys.path.insert(0,str(here/'_gpu'))
    cuda = Path(os.environ.get('CUDA_PATH', r'F:\anaconda\envs\py36\Library'))
    if (cuda/'bin').is_dir():
        os.environ['CUDA_PATH'] = str(cuda)
        os.environ['PATH'] = str(cuda/'bin')+os.pathsep+os.environ['PATH']
        if os.name=='nt':
            DLL_DIRS.append(os.add_dll_directory(str(cuda/'bin')))
    os.environ.setdefault('CUPY_CACHE_DIR',str(here/'_gpu_cache'))
    os.environ.setdefault('CUPY_ACCELERATORS','')
    # NVRTC on Windows needs an ASCII temporary path.
    if os.name=='nt':
        import tempfile
        cache=here/'_gpu_cache'
        cache.mkdir(exist_ok=True)
        tempfile.tempdir=str(cache)
        os.environ["TEMP"]=os.environ["TMP"]=str(cache)
    import cupy as cp
    cp.cuda.Device(0).use()
    return cp
