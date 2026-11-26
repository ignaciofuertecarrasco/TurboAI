"""Surrogate models trained on the CFD data sets.

``ScalarGP``
    Gaussian-process regression for one scalar output (loss, exit angle, ...). Kernel:
    constant * Matern(nu = 5/2) with one length scale per input (automatic relevance
    determination, ARD) + white noise. Gives a mean and a standard deviation; the length scales
    show which inputs matter.

``PODGP``
    Reduced-order model for a whole curve (the blade Mach distribution, 240 values). The curves are
    compressed with proper orthogonal decomposition (POD, i.e. PCA): each curve is the mean plus
    a few modes times coefficients. One ScalarGP per coefficient; the curve uncertainty is
    propagated from the coefficient uncertainties assuming independent modes.

``MLPEnsemble``
    Deep ensemble: several fully connected networks trained from different random
    initialisations; the mean of the members is the prediction, their spread the uncertainty
    (Lakshminarayanan et al., 2017).

Input features
--------------
``features(X, "physics")`` maps the raw phase 1 inputs (P0, T0, M2is, alpha) to aerodynamic
groups: (M2is, log10 Re2, alpha, T0). By similarity the flow depends on Mach, Reynolds and
incidence; T0 is kept to let the model show that it is irrelevant. ``"raw"`` leaves X unchanged
(used in phase 2, where the inputs are already non-dimensional).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

from turboai.flow import reynolds2


def features(X, mode="physics"):
    """Phase 1: X columns are P0 [Pa], T0 [K], M2is, alpha [deg]."""
    X = np.atleast_2d(X)
    if mode == "raw":
        return X.copy()
    Re = reynolds2(X[:, 0], X[:, 1], X[:, 2])
    return np.c_[X[:, 2], np.log10(Re), X[:, 3], X[:, 1]]


def _kernel(d):
    return (C(1.0, (1e-3, 1e3)) * Matern(length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e3), nu=2.5)
            + WhiteKernel(1e-4, (1e-9, 1e-1)))


class ScalarGP:
    """GP on standardised inputs and output; hyper-parameters by maximum marginal likelihood."""

    def __init__(self, feat="physics"):
        self.feat = feat

    def fit(self, X, y):
        F = features(X, self.feat)
        self.sx = StandardScaler().fit(F)
        self.sy = StandardScaler().fit(y.reshape(-1, 1))
        # several optimiser restarts: the marginal likelihood has local optima
        self.gp = GaussianProcessRegressor(_kernel(F.shape[1]), normalize_y=False, n_restarts_optimizer=4,
                                           random_state=0)
        self.gp.fit(self.sx.transform(F), self.sy.transform(y.reshape(-1, 1)).ravel())
        return self

    def predict(self, X, return_std=True):
        m, s = self.gp.predict(self.sx.transform(features(X, self.feat)), return_std=True)
        m = self.sy.inverse_transform(m.reshape(-1, 1)).ravel()
        s = s * self.sy.scale_[0]
        return (m, s) if return_std else m

    def length_scales(self):
        """ARD length scales in standardised input units (small = important input)."""
        return self.gp.kernel_.k1.k2.length_scale


class PODGP:
    """POD (PCA) of the training curves + one ScalarGP per retained mode coefficient."""

    def __init__(self, n_modes=8, feat="physics"):
        self.n_modes, self.feat = n_modes, feat

    def fit(self, X, Y):
        self.pca = PCA(self.n_modes).fit(Y)
        A = self.pca.transform(Y)
        self.gps = [ScalarGP(self.feat).fit(X, A[:, k]) for k in range(self.n_modes)]
        return self

    def predict(self, X, return_std=True):
        means, stds = zip(*[g.predict(X) for g in self.gps])
        A, S = np.stack(means, 1), np.stack(stds, 1)
        Y = self.pca.inverse_transform(A)
        # var(y_j) = sum_k var(a_k) * phi_kj^2  (modes treated as independent)
        std = np.sqrt((S[:, :, None] ** 2 * self.pca.components_[None] ** 2).sum(1))
        return (Y, std) if return_std else Y

    @property
    def energy(self):
        """Cumulative fraction of the training variance captured by the first k modes."""
        return np.cumsum(self.pca.explained_variance_ratio_)


@dataclass
class MLPConfig:
    hidden: int = 128
    layers: int = 3
    epochs: int = 3000
    lr: float = 3e-3
    wd: float = 1e-5
    n_ens: int = 5


class MLPEnsemble:
    """Deep ensemble of small MLPs mapping the input features to a full curve."""

    def __init__(self, cfg: MLPConfig | None = None, feat="physics"):
        self.cfg, self.feat = cfg or MLPConfig(), feat

    def _net(self, d_in, d_out):
        import torch.nn as nn
        layers, d = [], d_in
        for _ in range(self.cfg.layers):
            layers += [nn.Linear(d, self.cfg.hidden), nn.SiLU()]
            d = self.cfg.hidden
        layers.append(nn.Linear(d, d_out))
        return nn.Sequential(*layers)

    def fit(self, X, Y, verbose=False):
        import torch
        F = features(X, self.feat)
        self.sx, self.sy = StandardScaler().fit(F), StandardScaler().fit(Y)
        Xt = torch.tensor(self.sx.transform(F), dtype=torch.float32)
        Yt = torch.tensor(self.sy.transform(Y), dtype=torch.float32)
        self.nets = []
        for k in range(self.cfg.n_ens):
            torch.manual_seed(k)                    # members differ only by their initialisation
            net = self._net(Xt.shape[1], Yt.shape[1])
            opt = torch.optim.AdamW(net.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.cfg.epochs)
            for _ in range(self.cfg.epochs):        # full batch: the data sets are small
                opt.zero_grad()
                loss = ((net(Xt) - Yt) ** 2).mean()
                loss.backward()
                opt.step()
                sched.step()
            if verbose:
                print(f"  member {k}: final training MSE {loss.item():.2e}")
            self.nets.append(net.eval())
        return self

    def predict(self, X, return_std=True):
        import torch
        Xt = torch.tensor(self.sx.transform(features(X, self.feat)), dtype=torch.float32)
        with torch.no_grad():
            P = np.stack([self.sy.inverse_transform(n(Xt).numpy()) for n in self.nets])
        return (P.mean(0), P.std(0)) if return_std else P.mean(0)

    def export_onnx(self, path):
        """Export the first member, with the input/output scaling built in, to ONNX."""
        import torch
        net, sx, sy = self.nets[0], self.sx, self.sy

        class Scaled(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = net
                self.register_buffer("mx", torch.tensor(sx.mean_, dtype=torch.float32))
                self.register_buffer("sx", torch.tensor(sx.scale_, dtype=torch.float32))
                self.register_buffer("my", torch.tensor(sy.mean_, dtype=torch.float32))
                self.register_buffer("sy", torch.tensor(sy.scale_, dtype=torch.float32))

            def forward(self, f):
                return self.net((f - self.mx) / self.sx) * self.sy + self.my

        torch.onnx.export(Scaled(), torch.zeros(1, len(sx.mean_)), path, input_names=["features"],
                          output_names=["mis"], dynamic_axes={"features": {0: "n"}, "mis": {0: "n"}})


# metrics ----------------------------------------------------------------------------------------------
def r2(y, p):
    """Coefficient of determination."""
    y, p = np.asarray(y), np.asarray(p)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def coverage(y, mu, sd, z=1.96):
    """Fraction of true values inside the predicted 95 % interval (0.95 if well calibrated)."""
    return float(np.mean(np.abs(y - mu) <= z * sd))
