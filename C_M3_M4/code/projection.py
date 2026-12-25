"""Single-view fixed projection with posterior-based EM reconstruction.

Matrix convention: Z is N x D, means are N x K, gamma is D x K.
This is not a claim about the authors' unpublished M3/M4 training code.
"""
import numpy as np
import torch

K, EM_STEPS, VARIANCE = 64, 10, 0.1


def initialize(seed, features, width):
    # Reproducible, matched nn.Linear weights, EM column indices and cluster RNG.
    torch.manual_seed(seed)
    layer = torch.nn.Linear(features,width)
    w = np.ascontiguousarray(layer.weight.detach().numpy().T)
    b = layer.bias.detach().numpy().copy()
    cols = np.random.default_rng(seed).choice(width,size=K,replace=False)
    return w,b,cols

def project(x,w,b,activation,xp):
    z = x @ w
    z += b
    if activation == "leakyrelu":
        z = xp.where(z>=0,z,z*0.2)
    return z

def em(z,cols,xp):
    """Outside the gradient graph. Equal priors and isotropic covariance sigma I."""
    mu = xp.ascontiguousarray(z[:,cols])
    for _ in range(EM_STEPS):
        # gamma_jk = softmax_k(-||z_j-mu_k||²/(2*sigma)).
        # A per-column constant is omitted. Do not normalize the means to unit length.
        g = z.T @ mu
        g -= 0.5 * xp.sum(mu*mu,axis=0)
        g /= VARIANCE
        g -= xp.max(g,axis=1,keepdims=True)
        xp.exp(g,out=g)
        g /= xp.sum(g,axis=1,keepdims=True)
        # Eq. (3). Keep the original posterior for Eq. (4).
        mass = g.sum(0)
        mu = (z @ g) / xp.maximum(mass,1e-25)
    return mu, g, mu @ g.T

def output(z,r,xp):
    emb = z+r  # Equation (5), unit residual weight
    # As in the source, use unit-length node representations for K-means.
    return emb / xp.maximum(xp.sqrt(xp.sum(emb*emb,axis=1,keepdims=True)),1e-12)

