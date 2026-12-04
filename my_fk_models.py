import particles
import numpy as np

class BootstrapFeynmanKac(particles.FeynmanKac):
    '''
    Bootstrap Feynman-Kac for a state space model with states x_0,...,x_T and observations y_1,...,y_T.
    '''
    def __init__(self, ssm=None, data=None):
        self.ssm = ssm
        self.data = data

    # Necessary property to run the particle filter
    @property
    def T(self):
        return 0 if self.data is None else len(self.data)

    def M0(self, N):
        return self.ssm.PX0().rvs(size=N)

    def M(self, t, xp):
        return self.ssm.PX(t, xp).rvs(size=xp.shape[0])

    def logG(self, t, xp, x):
        return self.ssm.PY(t, xp, x).logpdf(self.data[t]) if t != 0 else np.zeros(x.shape[0])



class NudgedFeynmanKac(particles.FeynmanKac):
    '''
    Nudged bootstrap Feynman-Kac.
    After sampling from the transition kernel, a subset of N_nudged particles
    is pushed towards higher likelihood with one gradient step.
    The weights are NOT corrected for the nudge.
    '''
    def __init__(self, ssm=None, data=None, gamma=0.1,
                 N_nudged=None, clip=None, check_increase=True, use_gradient_log=True):
        self.ssm = ssm
        self.data = data
        self.gamma = gamma              # step size
        self.N_nudged = N_nudged        # number of nudged particles (default ceil(sqrt(N)))
        self.clip = clip                # max norm of a nudge step (None = no clipping)
        self.check_increase = check_increase
        self.use_gradient_log = use_gradient_log

    @property
    def T(self):
        return 0 if self.data is None else len(self.data)

    def M0(self, N):
        return self.ssm.PX0().rvs(size=N)

    def grad_logG(self, t, xp, x):
        '''Gradient of log G_t w.r.t. x, evaluated at each particle (same shape as x).
        Override in a subclass.'''
        raise NotImplementedError

    def batch_nudge(self, t, xp, x):
        N = x.shape[0]
        N_nudged = self.N_nudged if self.N_nudged is not None else int(np.ceil(np.sqrt(N)))
        N_nudged = min(N_nudged, N)
        idx = np.random.choice(N, size=N_nudged, replace=False)   # batch nudging
        y = self.data[t]

        # Nudging step, using either the gradient or the gradient of the log
        if self.use_gradient_log == True:
          x_new = x[idx] + self.gamma * self.grad_logG(t, xp[idx], x[idx])
        else:
          x_new = x[idx] + self.gamma * np.exp(self.logG(t, xp, x[idx]))[:, None] * self.grad_logG(t, xp[idx], x[idx])

        if self.check_increase:  # enforce Definition 1: likelihood must not decrease
            dist = self.ssm.PY
            old = dist(t, xp[idx], x[idx]).logpdf(y)
            new = dist(t, xp[idx], x_new).logpdf(y)
            keep = new >= old
            x_new = np.where(keep.reshape(-1, *([1] * (x.ndim - 1))), x_new, x[idx])

        x = x.copy()
        x[idx] = x_new
        return x

    def M(self, t, xp):
        x = self.ssm.PX(t, xp).rvs(size=xp.shape[0])
        if t != 0 and self.grad_logG is not None:   # logG is trivial at t = 0
            x = self.batch_nudge(t, xp, x)
        return x

    def logG(self, t, xp, x):
        return self.ssm.PY(t, xp, x).logpdf(self.data[t]) if t != 0 else np.zeros(x.shape[0])


class NudgedLinearGaussian(NudgedFeynmanKac):
    def grad_logG(self, t, xp, x):
        C = self.ssm.C_t[:, :, t]
        R = self.ssm.R
        grad = C.T @ np.linalg.solve(R, self.data[t].T - C @ x.T) 
        return grad.T


class NudgedLorenz(NudgedFeynmanKac):
    def grad_logG(self, t, xp, x):
        ko = self.ssm.ko
        grad = np.zeros_like(x)
        grad[:, 0] = ko * (np.ravel(self.data[t])[0] - ko * x[:, 0])
        return grad
