"""CoCo v1, equations (1) and (2). Only the four C datasets."""
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from scipy.linalg import inv
from sklearn.decomposition import PCA

# name: (N, F, clusters, projection dimension, source Adam LR, activation)
CONFIG = {"cora": (2708,1433,7,1500,5e-3,"leakyrelu"),
          "amap": (7650,745,8,500,1e-5,"linear"),
          "eat": (399,203,4,1500,1e-4,"linear"),
          "uat": (1190,239,4,500,1e-3,"linear")}
ALPHA, THRESHOLD, LAYERS = 0.2, 1e-4, 3

def normalized(a):
    """p.2: D^(-1/2) (A + I) D^(-1/2), retaining any input diagonal."""
    a = a + sp.eye(a.shape[0], format="csr")
    scale = sp.diags(1.0 / np.sqrt(np.asarray(a.sum(axis=1)).ravel()))
    return (scale @ a @ scale).tocsr()

def diffusion(local):
    """p.3: solve for PPR, sparsify, symmetrize. Threshold is an explicit choice."""
    # Form a single Fortran-order dense array for the inverse, then sparsify by blocks.
    a = local.toarray(order="F")
    a *= -(1.0-ALPHA)
    a.flat[::a.shape[0]+1] += 1.0
    ppr = inv(a,overwrite_a=True,check_finite=False)
    del a
    ppr *= ALPHA
    rows = []
    for i in range(0,ppr.shape[0],256):
        block = ppr[i:i+256]
        block[block < THRESHOLD] = 0.0
        rows.append(sp.csr_matrix(block))
    s = sp.vstack(rows,format="csr")
    return (s+s.T)*0.5

def scaled_filter(a):
    # Theorem 1: kappa is the largest eigenvalue of each normalized Laplacian.
    identity = sp.eye(a.shape[0],format='csr')
    lap = identity - a
    v0 = np.random.default_rng(731).standard_normal(a.shape[0])
    val, vec = eigsh(lap, k=1, which="LA", tol=1e-8, v0=v0)
    kappa = float(val[0])
    if not 0<kappa<=2.000001 or np.linalg.norm(lap@vec[:,0]-kappa*vec[:,0])>1e-6:
        raise ArithmeticError("Invalid Laplacian eigenpair")
    return (identity - lap/kappa).tocsr(), kappa

def load_graph(data, name):
    n, f, k, *_ = CONFIG[name]
    def source(suffix):
        return np.load(Path(data)/name/(name+"_"+suffix+".npy"), mmap_mode="r", allow_pickle=False)
    raw = source('adj')
    a = sp.csr_matrix(raw, dtype=np.float64)
    if a.shape!=(n,n) or (a-a.T).nnz or not np.isfinite(a.data).all():
        raise ValueError("Expected a finite symmetric adjacency")
    x = source('feat')
    y = np.array(source('label')).reshape(-1)
    if x.shape!=(n,f) or y.shape!=(n,) or len(np.unique(y))!=k:
        raise ValueError("Dataset mismatch "+name)
    local = normalized(a)
    glb = normalized(diffusion(local))
    return x, y, {"M3":scaled_filter(local),"M4":scaled_filter(glb)}

def views(x, operators, name, seed):
    # Retain the authors' Cora PCA setting. Never use class labels as input.
    if name=="cora":
        x = PCA(n_components=500,random_state=seed).fit_transform(x)
    r = {}
    for v,(op,_) in operators.items():
        a = np.asarray(x,dtype=np.float64)
        for _ in range(LAYERS):
            a = op @ a
        r[v] = np.ascontiguousarray(a,dtype=np.float32)
        if not np.isfinite(r[v]).all():
            raise ArithmeticError("Non-finite features")
    return r
