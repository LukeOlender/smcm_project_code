import numpy as np

from particles import state_space_models as ssm
from particles import distributions as dists

class LinearGaussianSSM(ssm.StateSpaceModel):
    def PX0(self):  # Distribution of X_0
        return dists.MvNormal(loc=self.mu_0, cov=self.var_0)
    
    def PX(self, t, xp):  # Distribution of X_t given X_{t-1}=xp (p=past)
        return dists.MvNormal(loc=xp, cov=self.Q)
    
    def PY(self, t, xp, x):  # Distribution of Y_t given X_t=x (and possibly X_{t-1}=xp)
        loc = (self.C_t[:, :, t] @ x.T).T
        return dists.MvNormal(loc=loc, cov=self.R)


class FixedStart(dists.ProbDist):
    """Dirac mass at x0 (the paper's fixed initial condition)."""
    def __init__(self, x0):
        self.x0 = x0

    def rvs(self, size=1):
        return np.tile(self.x0, (size, 1))

class LorenzTransition(dists.ProbDist):
    """Law of X_n given X_{n-1}: ts Euler-Maruyama steps (rvs only, no density)."""
    def __init__(self, xp, a, r, b, dt, ts):
        self.xp, self.a, self.r, self.b, self.dt, self.ts = xp, a, r, b, dt, ts

    def rvs(self, size=None):
        x = np.atleast_2d(self.xp).copy()
        for _ in range(self.ts):
            dx = np.stack([self.a * (x[:, 1] - x[:, 0]),
                           self.r * x[:, 0] - x[:, 1] - x[:, 0] * x[:, 2],
                           x[:, 0] * x[:, 1] - self.b * x[:, 2]], axis=1)
            x = x + self.dt * dx + np.sqrt(self.dt) * np.random.randn(*x.shape)
        return x

class Lorenz63SSM(ssm.StateSpaceModel):
    def PX0(self):
        return FixedStart(self.x0)
    
    def PX(self, t, xp):
        return LorenzTransition(xp, self.a, self.r, self.b, self.dt, self.ts)
    
    def PY(self, t, xp, x):
        return dists.Normal(loc=self.ko * np.atleast_2d(x)[:, 0], scale=1.)
