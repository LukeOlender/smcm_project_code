import warnings; warnings.simplefilter('ignore')  # hide warnings

# standard libraries
from matplotlib import pyplot as plt
import numpy as np
import particles

from particles.collectors import Moments

from my_ssms import LinearGaussianSSM  
from my_fk_models import BootstrapFeynmanKac, NudgedLinearGaussian 
from kalman_filter import kalman_filter

rng = np.random.default_rng()

# --- Parameter setup ---
# General parameters
T = 1000
d_x = 100
d_y = 20

# Initial measure parameters
mu_0 = np.zeros(d_x)
var_0 = np.eye(d_x)

# Transition kernel parameters
q = 0.1
Q = q * np.eye(d_x)

# Observation density parameters
p = 0.5
C_t = rng.binomial(1, p, size=(d_y, d_x, T + 1))
R = np.eye(d_y)

# --- State space model ---
my_model = LinearGaussianSSM(
    mu_0 = mu_0,
    var_0 = var_0,
    Q = Q,
    C_t = C_t,
    R = R,
)  


# --- Computing analytical means for comparison ---
A_t = np.repeat(np.eye(d_x)[:, :, None], T + 1, axis=2)
B_t = C_t
Sigma_t = np.repeat(Q[:, :, None], T + 1, axis=2)
Sigma_t[:, :, 0] = var_0
R_t = np.repeat(R[:, :, None], T + 1, axis=2)

def simulate_and_run_kalman():
  true_states, observations = my_model.simulate(T+1)  
  observations[0] = None
  y_kf = np.zeros((d_y, T + 1))
  for t in range(1, T + 1):
      y_kf[:, t] = observations[t]
  analytical_means, analytical_covariances = kalman_filter(
      T=T, 
      d_x=d_x, 
      A_t=A_t, 
      B_t=B_t, 
      Sigma_t=Sigma_t, 
      R_t=R_t, 
      y=y_kf
  )

  return true_states, observations, analytical_means


# --- Running the particle filters ---
N = 100                 # Number of particles
N_nudged = 50           # Number of nudged particles
gamma = 0.02            # Gradient nudge step size
n_runs = 1            # Number of simulations

filtered_means = []
def run_nmse(fk, true_states, analytical_means):
    # store_history=False saves memory and doesn't affect the estimates
    nmse_normalizing_factor = np.sum(np.array(true_states[1:]) ** 2)
    x_bar_1_T = analytical_means[:, 1:].T

    pf_run = particles.SMC(fk=fk, N=N, resampling='systematic',
                           collect=[Moments()], store_history=False)
    pf_run.run()
    filtered_means = np.array([m['mean'] for m in pf_run.summaries.moments])
    x_hat_1_T = filtered_means[1:]

    nmse = np.sum((x_bar_1_T - x_hat_1_T) ** 2) / nmse_normalizing_factor
    return nmse, filtered_means

print("Starting simulations.")
nmses_boot, nmses_nudge, nmses_nudge_no_log = [], [], []
for i in range(n_runs):
    # New trajectory and observations each run, shared by all three filters
    true_states, observations, analytical_means = simulate_and_run_kalman()

    fk_boot = BootstrapFeynmanKac(ssm=my_model, data=observations)
    fk_nudge = NudgedLinearGaussian(ssm=my_model, data=observations, N_nudged=N_nudged, gamma=gamma)
    #fk_nudge_no_log = NudgedLinear(ssm=my_model, data=observations, N_nudged=N_nudged,
    #                               gamma=gamma, use_gradient_log=False)

    nmse, means_boot = run_nmse(fk_boot, true_states, analytical_means)
    nmses_boot.append(nmse)
    nmse, means_nudge = run_nmse(fk_nudge, true_states, analytical_means)
    nmses_nudge.append(nmse)
    #nmses_nudge_no_log.append(run_nmse(fk_nudge_no_log, true_states, analytical_means))
    print(f"{100*(i+1)/n_runs}%")
print("Done.")

nmses_boot = np.array(nmses_boot)
nmses_nudge = np.array(nmses_nudge)
nmses_nudge_no_log = np.array(nmses_nudge_no_log)


# --- Plotting ---
# plt.style.use('ggplot')
# fig, ax = plt.subplots(figsize=(8, 6))
# ax.boxplot([nmses_boot, nmses_nudge])#, nmses_nudge_no_log])
# ax.set_xticklabels(['BPF', 'NuPF'], fontsize=22)
# # ax.set_xticklabels(['BPF', 'NuPF\n(gradient log)', 'NuPF\n(gradient)'], fontsize=13)
# ax.set_yscale('log')
# ax.set_ylabel('NMSE', fontsize=22, labelpad=12)
# ax.set_ylim(0.01, 1)
# ax.set_title(f'NMSE over {n_runs} runs (N={N})', fontsize=26, pad=15)
# ax.tick_params(axis='y', labelsize=20)
# ax.tick_params(axis='x', pad=8)
# fig.tight_layout(pad=2.0)

# Save plot as pdf
# filename = 'NMSE_500_runs_2_filters'
# fig.savefig(f'../Images/{filename}.pdf', bbox_inches='tight')


# --- Plotting norms of errors between estimated means and analytical means
# plt.style.use('ggplot')

# diff = analytical_means[:, 1:].T - filtered_means[1:, :]
# plt.figure()
# plt.plot(np.sqrt(np.sum(diff ** 2, axis=1)))
# plt.plot(np.sum(np.array(true_states) ** 2, axis = 1))


# plt.show(block=True)
plt.style.use("ggplot")
timesteps = np.arange(1, T + 1)

true_states = [true_state[0] for true_state in true_states]

chosen_means = means_nudge  # or means_boot
diff = analytical_means[:, 1:].T - chosen_means[1:, :]
error_norm = np.linalg.norm(diff, axis=1)
true_state_norm = np.linalg.norm(np.asarray(true_states[1:]), axis=1)

plt.figure()
plt.plot(timesteps, error_norm, label=r"$||\hat{x}_t - \bar{x}_t||_2$")
plt.plot(timesteps, true_state_norm, label="$||x_t||_2$")
plt.xlabel("Timestep $t$")
plt.ylabel("$L^2$ Norm")
plt.title("Posterior Mean Error Norm vs. True State Norm")
plt.legend()
plt.show(block=True)
