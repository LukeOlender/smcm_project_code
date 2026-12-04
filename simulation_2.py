import warnings; warnings.simplefilter('ignore')

import numpy as np
from matplotlib import pyplot as plt
import particles
from particles.collectors import Moments

from my_ssms import Lorenz63SSM
from my_fk_models import BootstrapFeynmanKac, NudgedLorenz



def run_filter(fk, N):
    pf_run = particles.SMC(fk=fk, N=N, resampling='systematic',
                           collect=[Moments()], store_history=False)
    pf_run.run()
    return np.array([m['mean'] for m in pf_run.summaries.moments])  # shape (T+1, 3)

def nmse(true_states, means):
    x_1_T = true_states[1:]
    return np.sum((x_1_T - means[1:]) ** 2) / np.sum(x_1_T ** 2)

def generate_boxplots(true_model, filter_mode, n_trials, N):
    nmses_boot = np.zeros(n_trials)
    nmses_nudge = np.zeros(n_trials)

    print("Starting simulations.")
    # Loop for different trials
    for i in range(n_trials):
        true_states, observations = true_model.simulate(T + 1)
        observations[0] = None        # no observation at t = 0
        true_states = np.array(true_states).reshape(T + 1, 3)

        fk_boot = BootstrapFeynmanKac(ssm=filter_model, data=observations)
        fk_nudge = NudgedLorenz(ssm=filter_model, data=observations, gamma=gamma,
                            use_gradient_log=True)  

        means_boot = run_filter(fk_boot, N)
        means_nudge = run_filter(fk_nudge, N)

        nmses_boot[i] = nmse(true_states, means_boot)
        nmses_nudge[i] = nmse(true_states, means_nudge)
        print(f"{100*(i+1)/n_trials}%")

    print("Done.")
    print(f"BPF  Mean NMSE: {nmses_boot.mean():.4f}")
    print(f"NuPF Mean NMSE: {nmses_nudge.mean():.4f}")

    nmses_boot = np.array(nmses_boot)
    nmses_nudge = np.array(nmses_nudge)

    # --- Plotting ---
    plt.style.use('ggplot')
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.boxplot([nmses_boot, nmses_nudge])
    ax.set_xticklabels(['BPF', 'NuPF'], fontsize=22)
    ax.set_yscale('log')
    ax.set_ylabel('NMSE', fontsize=22, labelpad=12)
    ax.set_ylim(0.01, 1)
    ax.set_title(f'NMSE over {n_trials} runs (N={N})', fontsize=26, pad=15)
    ax.tick_params(axis='y', labelsize=20)
    ax.tick_params(axis='x', pad=8)
    fig.tight_layout(pad=2.0)

    plt.show(block=True)

def plot_second_coordinate(N):
    true_states, observations = true_model.simulate(T + 1)
    observations[0] = None        # no observation at t = 0
    true_states = np.array(true_states).reshape(T + 1, 3)

    fk_boot = BootstrapFeynmanKac(ssm=filter_model, data=observations)
    fk_nudge = NudgedLorenz(ssm=filter_model, data=observations, gamma=gamma,
                        use_gradient_log=True)  
    
    means_boot = run_filter(fk_boot, N)
    means_nudge = run_filter(fk_nudge, N)

    print(f"BPF  NMSE: {nmse(true_states, means_boot):.4f}")
    print(f"NuPF NMSE: {nmse(true_states, means_nudge):.4f}")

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

# --- Parameter setup ---
T = 500                      # number of observations (t_f / t_s)
ts = 40
dt = 0.0005
a, r, b = 10., 28., 8/3
b_mis = b + 0.75              # misspecified b used by the filters
ko = 0.8
x0 = np.array([-5.91652, -5.52332, 24.5723])

# --- State space models ---
true_model = Lorenz63SSM(x0=x0, a=a, r=r, b=b, dt=dt, ts=ts, ko=ko)
filter_model = Lorenz63SSM(x0=x0, a=a, r=r, b=b_mis, dt=dt, ts=ts, ko=ko)


# --- Running the particle filters ---
N = 500
gamma = 0.75
n_trials = 500

# --- Running the simulations ---
generate_boxplots(true_model, filter_model, n_trials, N)
plot_second_coordinate(N)

