# -*- coding: utf-8 -*-
"""
Multiple Independent GP Models for Single Simulation.

This script trains multiple independent GP models for different nodes in a
single simulation. Features include:
- Per-node GP training
- Custom periodic phase kernels
- Comparative analysis across nodes
- Prior sampling visualization

Created on Mon Oct 27 10:57:39 2025
@author: gabri
"""

# %% Imports
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

import torch
import gpytorch
from gpytorch.kernels import (
    ConstantKernel,
    RBFKernel,
    MaternKernel,
    PeriodicKernel,
    AdditiveKernel,
    ProductKernel,
    LinearKernel,
    ScaleKernel,
)

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scipy.stats import norm
from sklearn.decomposition import PCA
from dataset_generation.simulation_generation import (
    generate_single_wntr_Net1_simulation,
)
from sklearn.metrics import mean_squared_error, mean_absolute_error


# %% Constants
timestep_s = 15 * 60
one_hour_s = 4 * timestep_s
one_day_s = 24 * one_hour_s
one_week_s = 7 * one_day_s
one_month_s = 30 * one_day_s
pattern_timestep_s = one_hour_s

sim_duration_s = one_month_s + 2 * one_day_s

noleak_period = sim_duration_s

leak_start_time = sim_duration_s
leak_end_time = sim_duration_s

sampling_rate = int(one_hour_s / timestep_s)
time = np.arange(0, sim_duration_s + timestep_s, timestep_s) / one_hour_s / 24

time_idx = (time * one_hour_s * 24) / timestep_s

leak_start_time_idx = int(leak_start_time / timestep_s)
leak_end_time_idx = int(leak_end_time / timestep_s)
noleak_data_end_idx = int(noleak_period / timestep_s)
noleak_data_train_idx = int(noleak_data_end_idx * 0.6)
noleak_data_val_idx = int(noleak_data_end_idx * 0.8)


print(f"len(time_idx): {len(time_idx)}")
print(f"leak_start_time_idx: {leak_start_time_idx}")
print(f"leak_end_time_idx: {leak_end_time_idx}")
print(f"noleak_data_end_idx: {noleak_data_end_idx}")
print(f"noleak_data_train_idx: {noleak_data_train_idx}")
print(f"noleak_data_val_idx: {noleak_data_val_idx}")
print(f"sampling_rate: {sampling_rate}")

default_Net1_daily_pattern = [
    1.0,
    1.0,
    1.2,
    1.2,
    1.4,
    1.4,
    1.6,
    1.6,
    1.4,
    1.4,
    1.2,
    1.2,
    1.0,
    1.0,
    0.8,
    0.8,
    0.6,
    0.6,
    0.4,
    0.4,
    0.6,
    0.6,
    0.8,
    0.8,
]
pattern_name = "default_Net1_daily_pattern"
pattern = default_Net1_daily_pattern
season_multiplier = 1
node_name_list = [
    "10",
    "11",
    "12",
    "13",
    "21",
    "22",
    "23",
    "31",
    "32",
    "2",
    "9",
]

leak_area = 0.0
leak_node = "22"
node_name = "22"
noise_level = 0.0
quantity = "pressure"

tank_controls = [
    {
        "low": {
            "initial_level_frac": 0.55,
            "low_level_frac": 0.4,
            "high_level_frac": 0.7,
        }
    },
    {
        "med": {
            "initial_level_frac": 0.75,
            "low_level_frac": 0.6,
            "high_level_frac": 0.9,
        }
    },
    {
        "high": {
            "initial_level_frac": 0.85,
            "low_level_frac": 0.7,
            "high_level_frac": 0.99,
        }
    },
]

num_simulations = 1

# %% Multiple simulation generation
simulation_time_series = np.empty(
    shape=(
        len(node_name_list),
        int((sim_duration_s + timestep_s) / timestep_s),
    )
)
control_lvl = tank_controls[0]
print(
    f"Generating simulation for season multiplier={season_multiplier} - {list(control_lvl.keys())[0]} control"
)
season_result = generate_single_wntr_Net1_simulation(
    inp_file="../networks/Net1.inp",
    sim_duration_seconds=sim_duration_s,
    timestep=timestep_s,
    base_daily_pattern=pattern,
    pattern_timestep=pattern_timestep_s,
    monthly_multiplier=season_multiplier,
    tank_controls=control_lvl,
    leak_node=leak_node,
    leak_area=leak_area,
    leak_start_time_seconds=leak_start_time,
    leak_end_time_seconds=leak_end_time,
    noise_std=noise_level,
)

if not season_result:
    print("Failed to run {season_name} - {control_lvl} control")
for node_idx, node_id in enumerate(node_name_list):
    simulation_time_series[node_idx, :] = season_result.node[quantity][
        node_id
    ].values

# %% Split dataset in no leak / leak datasets
from sklearn.preprocessing import StandardScaler

# Before defining X_train, X_val, X_test
scaler = StandardScaler()
time_idx_scaled = scaler.fit_transform(time_idx.reshape(-1, 1)).flatten()

# Train/Test NOLEAK
noleak_data_train = simulation_time_series[:, :noleak_data_train_idx]
noleak_data_val = simulation_time_series[
    :, noleak_data_train_idx:noleak_data_val_idx
]
noleak_data_test = simulation_time_series[:, noleak_data_val_idx:]


X_train, y_train = time_idx_scaled[:noleak_data_train_idx], noleak_data_train
assert X_train.shape[0] == y_train.shape[1]
X_val, y_val = (
    time_idx_scaled[noleak_data_train_idx:noleak_data_val_idx],
    noleak_data_val,
)
assert X_val.shape[0] == y_val.shape[1]
X_test, y_test = time_idx_scaled[noleak_data_val_idx:], noleak_data_test
assert X_test.shape[0] == y_test.shape[1]


if True:
    plt.figure()
    for node_idx in range(len(node_name_list)):
        plt.plot(
            time,
            simulation_time_series[node_idx, :],
            # color="green",
            label=f"Node: {node_name_list[node_idx]}",
        )
        # plt.plot(
        #     time[noleak_data_train_idx:noleak_data_end_idx],
        #     noleak_data_test[node_idx, :],
        #     color="blue",
        #     label="Test no leak data",
        # )

    plt.legend()
    plt.show()


# %% Sample Priors
class PeriodicPhaseKernel(gpytorch.kernels.Kernel):
    """
    A custom periodic kernel that includes a learnable phase shift parameter.
    This kernel is non-stationary.
    """

    is_stationary = False

    def __init__(self, phase_shift_constraint=None, **kwargs):
        super().__init__(**kwargs)

        # Register period_length parameter
        self.register_parameter(
            name="raw_period_length",
            parameter=torch.nn.Parameter(torch.zeros(*self.batch_shape, 1, 1)),
        )
        self.register_constraint(
            "raw_period_length", gpytorch.constraints.Positive()
        )

        # Register phase_shift parameter
        self.register_parameter(
            name="raw_phase_shift",
            parameter=torch.nn.Parameter(torch.zeros(*self.batch_shape, 1, 1)),
        )
        if phase_shift_constraint is None:
            # Constrain phase to be between 0 and the period
            phase_shift_constraint = gpytorch.constraints.Interval(
                0, 2 * torch.pi
            )
        self.register_constraint("raw_phase_shift", phase_shift_constraint)

    @property
    def period_length(self):
        return self.raw_period_length_constraint.transform(
            self.raw_period_length
        )

    @period_length.setter
    def period_length(self, value):
        self.initialize(
            raw_period_length=self.raw_period_length_constraint.inverse_transform(
                value
            )
        )

    @property
    def phase_shift(self):
        return self.raw_phase_shift_constraint.transform(self.raw_phase_shift)

    @phase_shift.setter
    def phase_shift(self, value):
        self.initialize(
            raw_phase_shift=self.raw_phase_shift_constraint.inverse_transform(
                value
            )
        )

    def forward(self, x1, x2, diag=False, **params):
        # Calculate angular frequency
        omega = 2 * torch.pi / self.period_length

        # Apply omega scale and broadcasting to get n x m matrices
        x1_scaled = omega * x1
        x2_scaled = omega * x2

        # Using the identity: cos(a)cos(b) = 0.5 * [cos(a-b) + cos(a+b)]
        # This makes the kernel non-stationary and includes the phase
        diff = x1_scaled - x2_scaled.transpose(-2, -1)
        sum_ = x1_scaled + x2_scaled.transpose(-2, -1)

        stationary_part = torch.cos(diff)
        non_stationary_part = torch.cos(sum_ + 2 * self.phase_shift)

        covar = 0.5 * (stationary_part + non_stationary_part)

        if diag:
            return covar.diag()
        return covar


def sample_untrained_priors(X: torch.tensor, y, kernel, num_draws, info, seed):
    num_samples = X.size(0)
    torch.manual_seed(seed)
    # kernel = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())
    # kernel.base_kernel.lengthscale = 0.1
    # kernel.outputscale = 1.0
    mean_vec = torch.zeros(num_samples)
    covar_matrix = kernel(X).evaluate()
    covar_matrix += 1e-6 * torch.eye(num_samples)
    prior_dist = gpytorch.distributions.MultivariateNormal(
        mean_vec, covar_matrix
    )

    prior_samples = prior_dist.sample(sample_shape=torch.Size([num_samples]))
    plt.figure(figsize=(10, 6))
    for i in range(num_draws):
        plt.plot(X.numpy(), prior_samples[i].numpy(), label=f"Sample {i+1}")

    plt.plot(
        X.numpy(), y.numpy(), label="Observed data", linewidth=5, alpha=0.2
    )

    plt.title(info)
    plt.xlabel("Input X")
    plt.ylabel("Function Value f(X)")
    plt.legend()
    plt.show()


periodic1 = PeriodicKernel()
periodic1.lengthscale = 0.5
periodic1.period_length = 50
periodic1.outputscale = 2

periodic2 = ScaleKernel(PeriodicPhaseKernel())
periodic2.base_kernel.period_length = torch.as_tensor(50)
periodic2.base_kernel.phase_shift = torch.as_tensor(5)
periodic2.outputscale = 100

kernel = periodic2

sample_untrained_priors(
    torch.from_numpy(X_train),
    torch.from_numpy(y_train[5, :]) - np.mean(y_train[5, :]),
    kernel,
    3,
    "Simple periodic kernel",
    42,
)


# %% Define Model
class ExactMultiGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, num_nodes, rank):
        super(ExactMultiGPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.MultitaskMean(
            gpytorch.means.ConstantMean(), num_tasks=num_nodes
        )
        self.covar_module = gpytorch.kernels.MultitaskKernel(
            gpytorch.kernels.MaternKernel()
            + gpytorch.kernels.PeriodicKernel(),
            # gpytorch.kernels.PiecewisePolynomialKernel(),
            num_tasks=num_nodes,
            rank=rank,
        )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultitaskMultivariateNormal(
            mean_x, covar_x
        )


# %% Train model
def validate_one_model(model, likelihood, X_val, y_val):
    model.eval()
    likelihood.eval()
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        output = model(X_val)
        loss = -mll(output, y_val)
        return loss


def train_one_model(
    X_train, y_train, X_val, y_val, train_iter, lr, print_rate=1
):
    num_nodes = y_train.shape[0]
    X_train, y_train = torch.tensor(
        X_train, dtype=torch.float32
    ), torch.tensor(y_train, dtype=torch.float32)
    X_val, y_val = torch.tensor(X_val, dtype=torch.float32), torch.tensor(
        y_val, dtype=torch.float32
    )
    # print(X_train.dtype, y_train.dtype)
    # noise_constraint = gpytorch.constraints.GreaterThan(1e-6)
    likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(
        num_tasks=num_nodes,  # noise_constraint=noise_constraint
    )
    model = ExactMultiGPModel(X_train, y_train, likelihood, num_nodes, rank=2)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    for i in range(train_iter):
        likelihood.train()
        model.train()
        optimizer.zero_grad()
        output = model(X_train)
        # print(y_train.dtype)
        loss = -mll(output, y_train)
        loss.backward()
        if i % print_rate == 0:
            val_loss = validate_one_model(model, likelihood, X_val, y_val)
            print(
                "Iter %d/%d - Loss: %.3f   Val loss: %.3f   noise: %.3f"
                % (
                    i + 1,
                    train_iter,
                    loss.item(),
                    val_loss.item(),
                    model.likelihood.noise.item(),
                )
            )
        optimizer.step()

    return model, likelihood


def predict(model, likelihood, x_test):
    model.eval()
    likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        pred = likelihood(model(x_test))
        return pred


training_iterations = 20
downsample_idx = X_train % sampling_rate == 0
nodes = ["21", "22", "23"]
selected_nodes_idx = np.array([node_name_list.index(node) for node in nodes])
learning_rate = 0.1
model, likelihood = train_one_model(
    X_train,
    y_train[selected_nodes_idx, :],
    X_val,
    y_val[selected_nodes_idx, :],
    training_iterations,
    learning_rate,
    print_rate=5,
)

predictions = predict(
    model, likelihood, torch.tensor(X_test, dtype=torch.float32)
)


# %% Utils
def plot_predictions(x, y, dist, info, nodes_to_plot):
    y_hat = dist.mean.T
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    for ni, node in enumerate(nodes_to_plot):
        ax.plot(x, y[ni, :], color="blue")
        ax.plot(x, y_hat[ni, :], label=node)
        lower, upper = dist.confidence_region()
        ax.fill_between(
            x,
            lower.numpy().T[ni, :],
            upper.numpy().T[ni, :],
            alpha=0.5,
        )
    ax.legend()


def evaluate_by_node(y, y_hat, metrics, info):
    print(f"\n{info}")
    for k, v in metrics.items():
        print(f"{k.capitalize()}: {v(y,y_hat):.3f}")


def eavluate_overall(y, y_hat, metrics, info):
    pass


plot_predictions(X_test, y_test[selected_nodes_idx, :], predictions, "", nodes)
