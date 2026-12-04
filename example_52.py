import warnings; warnings.simplefilter('ignore')

import numpy as np
from matplotlib import pyplot as plt
import particles
from particles.collectors import Moments

from my_ssms import Lorenz63SSM
from my_fk_models import BootstrapFeynmanKac, NudgedLorenz

# --- Parameter setup ---
T = 500                       # number of observations (t_f / t_s)
ts = 40
dt = 0.0005
a, r, b = 10., 28., 8/3
b_mis = b + 0.75              # misspecified b used by the filters
ko = 0.8
x0 = np.array([-5.91652, -5.52332, 24.5723])

# --- State space models ---
true_model = Lorenz63SSM(x0=x0, a=a, r=r, b=b, dt=dt, ts=ts, ko=ko)
filter_model = Lorenz63SSM(x0=x0, a=a, r=r, b=b_mis, dt=dt, ts=ts, ko=ko)

# --- Simulate data from the true model ---
true_states, observations = true_model.simulate(T + 1)
observations[0] = None        # no observation at t = 0
true_states = np.array(true_states).reshape(T + 1, 3)

# --- Running the particle filters ---
N = 500
gamma = 0.75

fk_boot = BootstrapFeynmanKac(ssm=filter_model, data=observations)
fk_nudge = NudgedLorenz(ssm=filter_model, data=observations, gamma=gamma,
                        use_gradient_log=True)   # nudges with grad of g, as in the paper

def run_filter(fk):
    pf_run = particles.SMC(fk=fk, N=N, resampling='systematic',
                           collect=[Moments()], store_history=False)
    pf_run.run()
    return np.array([m['mean'] for m in pf_run.summaries.moments])  # shape (T+1, 3)

def nmse(means):
    x_1_T = true_states[1:]
    return np.sum((x_1_T - means[1:]) ** 2) / np.sum(x_1_T ** 2)

means_boot = run_filter(fk_boot)
means_nudge = run_filter(fk_nudge)

print(f"BPF  NMSE: {nmse(means_boot):.4f}")
print(f"NuPF NMSE: {nmse(means_nudge):.4f}")

# --- Plotting the second coordinate ---
plt.style.use('ggplot')
fig, ax = plt.subplots(figsize=(10, 5))
t_grid = np.arange(T + 1)
ax.plot(t_grid, true_states[:, 2], 'k', label='True')
ax.plot(t_grid, means_boot[:, 2], label='BPF mean')
ax.plot(t_grid, means_nudge[:, 2], label='NuPF mean')
ax.set_xlabel('Observation time $n$')
ax.set_ylabel('$x_3$')
ax.set_title(f'Second coordinate of the state (N={N})')
ax.legend()
fig.tight_layout()
plt.show(block=True)

# plt.style.use('ggplot')
# fig = plt.figure(figsize=(9, 7))
# ax = fig.add_subplot(projection='3d')
# ax.plot(*true_states.T, 'k', lw=1, label='True')
# ax.plot(*means_boot.T, lw=1, label='BPF mean')
# ax.plot(*means_nudge.T, lw=1, label='NuPF mean')
# ax.set_xlabel('$x_1$')
# ax.set_ylabel('$x_2$')
# ax.set_zlabel('$x_3$')
# ax.set_title(f'Lorenz 63 trajectory (N={N})')
# ax.legend()
# fig.tight_layout()
# plt.show(block=True)
