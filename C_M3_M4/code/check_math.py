"""Tiny unlabeled checks: compare calculations with independent PyTorch autograd."""
import sys
import numpy as np
import torch
from device import backend
import projection as p
from graph import normalized,scaled_filter
from scipy import sparse
def test(xp):
    rng=np.random.default_rng(8)
    x=rng.standard_normal((47,13)).astype('float32')*.25
    w,b,cols=p.initialize(4,13,101)
    for act in ('linear','leakyrelu'):
        xg,wg,bg,ids=map(xp.asarray,(x,w,b,cols))
        z=p.project(xg,wg,bg,act,xp)
        def cpu(a):return a if xp is np else xp.asnumpy(a)
        mu,g,r=p.em(z,ids,xp)
        mu0=torch.tensor(cpu(z)[:,cols]).double()
        zt=torch.tensor(cpu(z)).double()
        for _ in range(p.EM_STEPS):
            # Direct squared distances, avoiding the fast dot-product identity.
            sq=(zt[:,:,None]-mu0[:,None,:]).square().sum(0)
            g0=torch.softmax(-sq/(2*p.VARIANCE),dim=1)
            mu0=(zt@g0)/g0.sum(0)
        ref=mu0@g0.T
        for a,bref in [(g,g0),(mu,mu0),(r,ref),(r.sum(1),zt.sum(1))]:
            np.testing.assert_allclose(cpu(a),bref.numpy(),rtol=3e-4,atol=3e-5)
        z0=z*0.9
        dw,db=p.gradients(xg,z,z0,r,act,xp)
        wt,bt=torch.tensor(w,requires_grad=True),torch.tensor(b,requires_grad=True)
        v=torch.tensor(x)@wt+bt
        if act=='leakyrelu':v=torch.nn.functional.leaky_relu(v,negative_slope=.2)
        # For fixed EM, d/dZ is the gradient through the residual alone.
        mt,gt=torch.tensor(cpu(mu)),torch.tensor(cpu(g))
        lhs=((v[:,:,None]-mt[:,None,:])**2*gt).sum()/v.shape[1]
        loss=lhs+p.ANCHOR_WEIGHT*(v-torch.tensor(cpu(z0))).square().sum()/v.shape[1]
        loss.backward()
        for a,bref in [(dw,wt.grad),(db,bt.grad)]:
            np.testing.assert_allclose(cpu(a),bref.numpy(),rtol=1e-4,atol=5e-6)
        opt=torch.optim.Adam([wt,bt],lr=.001)
        opt.step()
        for a,grad,bref in [(wg.copy(),dw,wt),(bg.copy(),db,bt)]:
            p.adam(a,grad,xp.zeros_like(a),xp.zeros_like(a),.001,1,xp)
            np.testing.assert_allclose(cpu(a),bref.detach().numpy(),rtol=1e-4,atol=1e-5)
        print(act,'EM, reconstruction, conservation, gradient, Adam OK')
    a=normalized(sparse.csr_matrix([[0.,1.,0.],[1.,0.,1.],[0.,1.,0.]]))
    f,kap=scaled_filter(a)
    expected=np.linalg.eigvalsh(np.eye(3)-a.toarray()).max()
    assert abs(kap-expected)<1e-7
    np.testing.assert_allclose(f.toarray(),np.eye(3)-(np.eye(3)-a.toarray())/expected,atol=1e-7)
    print('filter OK')
if __name__=='__main__':
    test(backend('cuda' if '--cuda' in sys.argv else 'cpu'))
