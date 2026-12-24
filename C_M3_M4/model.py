import torch
import math
import torch.nn as nn
import torch.nn.functional as F


class Compact_learning(object):
    def __init__(self, k=32, stage_num=9, beta=3, lamd=1, momentum=0.9):
        self.k = k
        self.lamd = lamd
        self.stage_num = stage_num
        self.beta = beta
        self.momentum = momentum

    def __call__(self, embds):
        b, n = embds.size()
        if not hasattr(self, "mu"):
            # sample the random init once at the first call, reuse afterwards
            self.mu = torch.empty(b, self.k, device=embds.device).normal_(0, math.sqrt(2. / self.k))
            self.mu = F.normalize(self.mu, p=2, dim=0)
        mu = self.mu
        embd_nor = embds / (embds.norm(dim=0, keepdim=True))
        _embds = embds / (embds.norm(dim=0, keepdim=True))

        with torch.no_grad():
            for i in range(self.stage_num):
                _embds_t = _embds.permute(1, 0)  # n * b
                z = torch.mm(_embds_t, mu)  # n * k
                z = z / self.lamd
                z = F.softmax(z, dim=1)
                z = z / (1e-6 + z.sum(dim=0, keepdim=True))
                mu = torch.mm(_embds, z)  # b * k
                mu = mu / (1e-6 + mu.norm(dim=0, keepdim=True))
        z_t = z.permute(1, 0)  # k * n
        _embds = torch.mm(mu, z_t)  # b * n
        return self.beta * _embds + embd_nor


class SingleViewCompact(nn.Module):
    """M3/M4: apply the CoCo encoder and EM reconstruction to N rows only."""

    def __init__(self, input_dim, args):
        super().__init__()
        self.encoder = nn.Linear(input_dim, args.dims)
        self.activate = {"ident": nn.Identity(), "leakyrelu": nn.LeakyReLU(0.2)}[args.activate]
        self.compact = Compact_learning(args.k, args.stage_num, args.beta, args.lamd)

    @torch.no_grad()
    def forward(self, filtered):
        # The source has no single-view loss. Fit the subspace by EM with a
        # fixed projection. Never concatenate another view or fuse predictions.
        z = self.activate(self.encoder(filtered))
        return F.normalize(self.compact(z), p=2, dim=1)


class compact_net(nn.Module):
    def __init__(self, input_dim, hidden_dim, act, k, stage_num, beta, cluster_num, lamd=1):
        super(compact_net, self).__init__()
        self.mlp1 = nn.Linear(input_dim, hidden_dim)
        self.mlp2 = nn.Linear(input_dim, hidden_dim)
        self.compact = Compact_learning(k, stage_num, beta, lamd)

        if act == "ident":
            self.activate = lambda x: x
        elif act == "sigmoid":
            self.activate = nn.Sigmoid()
        elif act == "relu":
            self.activate = nn.ReLU()
        elif act == "leakyrelu":
            self.activate = nn.LeakyReLU(0.2, inplace=True)

        self.reset()

    def reset(self):
        self.mlp1.reset_parameters()
        self.mlp2.reset_parameters()

    def forward(self, X_l, X_g, A):
        Z1 = self.activate(self.mlp1(X_l))
        Z2 = self.activate(self.mlp2(X_g))
        all_embedding = torch.cat((Z1, Z2), dim=0)
        all_embedding = self.compact(all_embedding)

        Z1, Z2 = torch.split(all_embedding, all_embedding.size(0) // 2)
        Z1, Z2 = F.normalize(Z1, dim=1, p=2), F.normalize(Z2, dim=1, p=2)
        return Z1, Z2
