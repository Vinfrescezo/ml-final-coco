"""Equation-based single-view ablation and a separate projection training hypothesis.

Matrix convention: Z is N x D, means are N x K, gamma is D x K.
This is not a claim about the authors' unpublished M3/M4 training code.
"""
import numpy as np
import torch

K, EM_STEPS, VARIANCE = 64, 10, 0.1
EPOCHS, ANCHOR_WEIGHT = 1000, 1.0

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

def diagnostics(z,z0,w,w0,mu,g,r,xp):
    """Theorem 2 check and exact training objective at a checkpoint."""
    mass = g.sum(0)
    # E[||Z_j - mu_k||²] averaged over columns plus squared distance to Z0.
    den = z.shape[1]
    cost = (xp.sum(z*(z-2*r))+xp.sum((mu*mu)*mass))/den
    preserve = xp.sum((z-z0)**2)/den
    row_error = xp.max(xp.abs(r.sum(1)-z.sum(1)))/xp.maximum(1.,xp.max(xp.abs(z).sum(1)))
    g_error = xp.max(xp.abs(g.sum(1)-1))
    change = xp.linalg.norm(w-w0)/xp.linalg.norm(w0)
    stats = [float(v) for v in (cost+ANCHOR_WEIGHT*preserve,cost,preserve,
              change,row_error,g_error,mass.min(),xp.sum(xp.var(z+r,axis=0)),
              xp.sum(xp.var(mu,axis=1))/xp.maximum(1e-20,xp.sum(xp.var(z,axis=1))))]
    if not np.isfinite(stats).all() or stats[4]>3e-5 or stats[5]>3e-5 or stats[7]<=0:
        raise ArithmeticError("Numerical or conservation failure: "+str(stats))
    return stats

def gradients(x,z,z0,r,activation,xp):
    """Derivative with the EM solution detached, including the Eq. (5) residual.
    Eq. (8) optimizes means in the paper. Here we test a NEW use of it for W,b.
    The same-view target Z0 keeps a constant representation from trivially winning.
    With gamma and means fixed, dL/dZ = 2/D * (Z - R + lambda*(Z-Z0)).
    R = mu @ gamma.T. Z is the residual branch. No label is available here.
    """
    dz = (1+ANCHOR_WEIGHT)*z
    dz -= r
    dz -= ANCHOR_WEIGHT*z0
    dz *= 2.0/z.shape[1]
    if activation == "leakyrelu":
        dz *= xp.where(z>0, xp.float32(1.), xp.float32(0.2))
    return x.T@dz, dz.sum(0)

def adam(v,grad,mom,var,lr,step,xp):
    mom *= 0.9
    mom += 0.1*grad
    var *= 0.999
    var += 0.001*(grad*grad)
    v -= (lr/(1.0-0.9**step))*mom/(xp.sqrt(var/(1.0-0.999**step))+1e-8)

def paired(features, params, activation, lr, xp, checkpoint=None, epochs=EPOCHS):
    """Return step 0 and the unselected final step from the exact same trajectory."""
    x = xp.asarray(features)
    w0,b0,cols = [xp.asarray(p) for p in params]
    w,b = w0.copy(), b0.copy()
    mw,vw = xp.zeros_like(w),xp.zeros_like(w)
    mb,vb = xp.zeros_like(b),xp.zeros_like(b)
    z0 = project(x,w0,b0,activation,xp)
    for step in range(epochs+1):
        z = z0 if step==0 else project(x,w,b,activation,xp)
        mu,g,r = em(z,cols,xp)
        if step in (0,1,epochs) or step%100==0:
            stats = diagnostics(z,z0,w,w0,mu,g,r,xp)
            if step and stats[3]<=0:
                raise AssertionError("Projection weights were not updated")
            if checkpoint is not None:
                checkpoint(step,stats)
        if step in (0,epochs):
            y = output(z,r,xp)
            yield ('fixed' if step==0 else 'trained_proxy'), (y if xp is np else xp.asnumpy(y)), stats
        if step==epochs:
            break
        dw,db = gradients(x,z,z0,r,activation,xp)
        adam(w,dw,mw,vw,lr,step+1,xp)
        adam(b,db,mb,vb,lr,step+1,xp)
