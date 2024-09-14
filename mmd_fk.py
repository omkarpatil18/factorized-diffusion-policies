import numpy as np
import torch
import mujoco
from datagen.gen_primitives.diffik import DiffIK


class RBF:
    """Radial Basis Function kernel"""

    def __init__(self, device, n_kernels=5, mul_factor=2.0, bandwidth=None):
        super().__init__()
        self.bandwidth_multipliers = mul_factor ** (
            torch.arange(n_kernels) - n_kernels // 2
        ).to(device)
        self.bandwidth = bandwidth

    def get_bandwidth(self, L2_distances):
        if self.bandwidth is None:
            n_samples = L2_distances.shape[0]
            return L2_distances.data.sum() / (n_samples**2 - n_samples)

        return self.bandwidth

    def __call__(self, X):
        """Expected shape: num_samples, traj_len, js_dim"""
        X = torch.reshape(X, (X.shape[0], -1))
        L2_distances = torch.cdist(X, X) ** 2
        return torch.exp(
            -L2_distances[None, ...]
            / (self.get_bandwidth(L2_distances) * self.bandwidth_multipliers)[
                :, None, None
            ]
        ).sum(dim=0)


class RQ:
    """Rational Quadratic kernel"""

    def __init__(self, bandwidth=1):
        super().__init__()
        self.bandwidth = bandwidth

    def __call__(self, X):
        L2_distances = torch.cdist(X, X) ** 2
        return torch.pow(1 + L2_distances * self.bandwidth / 2, -2)


class FK:
    """Forward Kinematics kernel: https://arxiv.org/pdf/1910.06451"""

    def __init__(self, cfg) -> None:
        self.cfg = cfg

    def __call__(self, X):
        """Expected shape: num_samples, traj_len, model.nbody, ts_dim"""
        num_samples, traj_len, nbody, _ = X.shape
        rq = RQ()
        rq_list = []
        for i in range(traj_len):
            rq_list_i = []
            for nb in range(nbody):
                rq_list_i.append(rq(torch.reshape(X[:, i, nb, :], (num_samples, -1))))
            # # weighted average
            # W = torch.tensor([i+1 for i in range(nbody)], device=self.cfg.device)[:, None, None]
            # rq_list.append(torch.sum(torch.stack(rq_list_i) * W, dim=0) / torch.sum(W))
            rq_list.append(torch.sum(torch.stack(rq_list_i), dim=0) / nbody)
        return torch.sum(torch.stack(rq_list), dim=0)  # / len(rq_list)


class MMD_FK:
    """MMD-FK distance metric. fk=True calculates the distance in task space, fk=False in joint space."""

    def __init__(self, cfg, fk=True):
        super().__init__()
        self.kernel = FK(cfg)
        self.fk = fk
        self.cfg = cfg

    def dist(self, X, Y):
        D = torch.vstack([X, Y])
        X_size = X.shape[0]

        if self.fk:
            diffik = DiffIK(None, sample_ori=True, gui=False)
            model = diffik.model
            data = diffik.data

            num_samples = D.shape[0]
            traj_len = D[0].shape[0]
            D_fk = torch.zeros(
                num_samples, traj_len, model.nbody, 3, device=self.cfg.device
            )
            for i in range(num_samples):
                Di = D[i]
                for j in range(traj_len):
                    data.qpos[:] = Di[j].cpu().numpy()
                    mujoco.mj_forward(model, data)
                    D_fk[i, j] = torch.as_tensor(
                        data.xpos.copy(), device=self.cfg.device
                    )
            D = D_fk

        K = self.kernel(D)
        XX = K[:X_size, :X_size].mean()
        XY = K[:X_size, X_size:].mean()
        YY = K[X_size:, X_size:].mean()
        return XX - 2 * XY + YY
