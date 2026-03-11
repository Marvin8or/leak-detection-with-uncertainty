# -*- coding: utf-8 -*-
"""
Multitask Gaussian Process Regression for Water Distribution Networks.

This script implements multitask GP models to simultaneously forecast pressure
at multiple network nodes. Features include:
- Multi-output GP using GPyTorch's MultitaskKernel
- Autoregressive feature engineering with lag features
- PCA-based dimensionality reduction
- Training/validation/test split on no-leak data
- Evaluation on leak scenarios for anomaly detection

Created on Wed Oct 29 10:27:52 2025
@author: gabri
"""
# %% Imports
import os
import sys
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt

import torch
import gpytorch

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

sim_duration_s = one_month_s + one_week_s
noleak_period = one_month_s
analyisis_period = one_day_s

leak_start_time = one_month_s + 4 * one_day_s
leak_end_time = sim_duration_s

sampling_rate = int(one_hour_s / timestep_s)
time = np.arange(0, sim_duration_s + timestep_s, timestep_s) / one_hour_s / 24

time_idx = ((time * one_hour_s * 24) / timestep_s).astype(int)
analyisis_period_idx = int(analyisis_period / timestep_s)

leak_start_time_idx = int(leak_start_time / timestep_s)
leak_end_time_idx = int(leak_end_time / timestep_s)
noleak_data_end_idx = int(noleak_period / timestep_s)
noleak_data_train_idx = int(noleak_data_end_idx * 0.8)


print(f"len(time_idx): {len(time_idx)}")
print(f"analyisis_period_idx: {analyisis_period_idx}")
print(f"leak_start_time_idx: {leak_start_time_idx}")
print(f"leak_end_time_idx: {leak_end_time_idx}")
print(f"noleak_data_end_idx: {noleak_data_end_idx}")
print(f"noleak_data_train_idx: {noleak_data_train_idx}")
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

leak_area = 0.001
leak_node = "22"
node_name = "22"
noise_level = 0.05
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
# Train/Test NOLEAK

# Get critical timestamps in downsampled data
node_idx = node_name_list.index("22")
noleak_data_train = torch.from_numpy(
    simulation_time_series[:, :noleak_data_train_idx]
)
noleak_data_test = torch.from_numpy(
    simulation_time_series[:, noleak_data_train_idx:noleak_data_end_idx]
)

noleak_data = torch.from_numpy(simulation_time_series[:, :noleak_data_end_idx])
leak_data = torch.from_numpy(simulation_time_series[:, noleak_data_end_idx:])


if False:
    plt.figure()
    plt.title(f"Train|Test split for Node: '{node_name_list[node_idx]}'")
    plt.plot(
        time[:noleak_data_train_idx],
        noleak_data_train[node_idx, :],
        color="green",
        label="Train no leak data",
    )
    plt.plot(
        time[noleak_data_train_idx:noleak_data_end_idx],
        noleak_data_test[node_idx, :],
        color="blue",
        label="Test no leak data",
    )
    plt.plot(
        time[noleak_data_end_idx:],
        leak_data[node_idx, :],
        color="red",
        label="Test leak data",
    )
    plt.vlines(
        [time[leak_start_time_idx], time[leak_end_time_idx]],
        np.min(simulation_time_series[node_idx, :]),
        np.max(simulation_time_series[node_idx, :]),
        color="black",
        linestyles="--",
        label="Leak start-end",
    )
    plt.xlabel("Time[d]")
    plt.ylabel("Cluster summed pressure")
    plt.legend()
    plt.show()
# %% Format data multitask


def calculate_lag_features(
    X: torch.Tensor, lags: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Calculate lag features for time series autoregression.

    Args:
        X: Input time series tensor (1D).
        lags: Number of lag features to create.

    Returns:
        Tuple of (features, targets) where:
            - features: Tensor of shape (n-lags, lags) containing lag features
            - targets: Tensor of shape (n-lags,) containing target values
    """
    n = len(X)
    features = torch.empty(size=(n - lags, lags))
    targets = torch.empty(size=(n - lags,))
    for ri in range(n - lags):
        features[ri, :] = X[ri : ri + lags]
        targets[ri] = X[ri + lags]

    return features, targets


def format_data_multitask(X, lags):
    num_nodes = X.shape[0]
    n = X.shape[1]
    features = torch.empty(size=(num_nodes, n - lags, lags))
    targets = torch.empty(
        size=(
            num_nodes,
            n - lags,
        )
    )
    for ni in range(num_nodes):
        node_features, node_targets = calculate_lag_features(X[ni, :], lags)
        features[ni] = node_features
        targets[ni] = node_targets

    return features, targets


def scale_by_node(data, mean, std, nan_replacement=1e-6):
    # data [N, X-lags, lags]
    # mean, std [N, 1]
    assert data.size(0) == mean.size(0) and data.size(0) == std.size(0)
    scaled_data = (data - mean) / std
    scaled_data[torch.isnan(scaled_data)] = nan_replacement
    return scaled_data


def fit_transform_PCA_by_node(scaled_data, n_components=5):
    pcas = []
    transformed_data = torch.empty(
        size=(scaled_data.size(0), scaled_data.size(1), n_components)
    )
    for ni in range(scaled_data.size(0)):
        pca = PCA(n_components=n_components)
        transformed_data[ni] = torch.tensor(
            pca.fit_transform(scaled_data[ni]), dtype=torch.float32
        )
        pcas.append(pca)

    return transformed_data, pcas


def transform_PCA_by_node(scaled_data, pcas):
    transformed_data = torch.empty(
        size=(scaled_data.size(0), scaled_data.size(1), pcas[0].n_components)
    )

    for ni in range(scaled_data.size(0)):
        transformed_data[ni] = torch.tensor(
            pcas[ni].transform(scaled_data[ni]), dtype=torch.float32
        )

    return transformed_data


if True:
    lags = 150
    components = 10
    nodes = ["21", "22", "23"]
    selected_nodes_idx = np.array(
        [node_name_list.index(node) for node in nodes]
    )

    X_train, y_train = format_data_multitask(noleak_data_train, lags)
    train_mean = torch.mean(X_train, dim=(1, 2), keepdim=True)
    train_std = torch.std(X_train, dim=(1, 2), keepdim=True)
    X_train, y_train = scale_by_node(
        X_train, train_mean, train_std
    ), scale_by_node(y_train, train_mean.squeeze(-1), train_std.squeeze(-1))
    y_train = y_train[selected_nodes_idx, :].permute(1, 0)

    X_train, pcas = fit_transform_PCA_by_node(X_train, n_components=components)
    num_samples_train = X_train.shape[1]
    num_features = X_train.shape[2]
    X_train = (
        X_train[selected_nodes_idx, :]
        .permute(1, 0, 2)
        .reshape(num_samples_train, -1)
    )

    X_val, y_val = format_data_multitask(noleak_data_test, lags)
    X_val, y_val = scale_by_node(X_val, train_mean, train_std), scale_by_node(
        y_val, train_mean.squeeze(-1), train_std.squeeze(-1)
    )
    y_val = y_val[selected_nodes_idx, :].permute(1, 0)

    X_val = transform_PCA_by_node(X_val, pcas)
    num_samples_val = X_val.shape[1]
    X_val = (
        X_val[selected_nodes_idx, :]
        .permute(1, 0, 2)
        .reshape(num_samples_val, -1)
    )

    # X_test, y_test = format_data_multitask(leak_data, lags)
    # X_test, y_test = scale_by_node(
    #     X_test, train_mean, train_std
    # ), scale_by_node(y_test, train_mean.squeeze(-1), train_std.squeeze(-1))
    # X_test = transform_PCA_by_node(X_test, pcas)

    print(f"X_train: {X_train.dtype}")
    print(f"y_train: {y_train.dtype}")
    print(f"X_val: {X_val.dtype}")
    print(f"y_val: {y_val.dtype}")
    # print(f"X_test: {X_test.dtype}")
    # print(f"y_test: {y_test.dtype}")

    print(f"X_train hasnan: {bool(torch.sum(torch.isnan(X_train)))}")
    print(f"y_train hasnan: {bool(torch.sum(torch.isnan(y_train)))}")
    print(f"X_val hasnan: {bool(torch.sum(torch.isnan(X_val)))}")
    print(f"y_val hasnan: {bool(torch.sum(torch.isnan(y_val)))}")
    # print(f"X_test hasnan: {bool(torch.sum(torch.isnan(X_test)))}")
    # print(f"y_test hasnan: {bool(torch.sum(torch.isnan(y_test)))}")

    print(
        "Allocated memory X_train: %.3f MB"
        % ((X_train.nelement() * X_train.element_size()) / (1024 * 1024))
    )
    print(
        "Allocated memory y_train: %.3f MB"
        % ((y_train.nelement() * y_train.element_size()) / (1024 * 1024))
    )

    print(
        "Allocated memory X_val: %.3f MB"
        % ((X_val.nelement() * X_val.element_size()) / (1024 * 1024))
    )
    print(
        "Allocated memory y_val: %.3f MB"
        % ((y_val.nelement() * y_val.element_size()) / (1024 * 1024))
    )

    # print(
    #     "Allocated memory X_test: %.3f MB"
    #     % ((X_test.nelement() * X_test.element_size()) / (1024 * 1024))
    # )

    # print(
    #     "Allocated memory y_test: %.3f MB"
    #     % ((y_test.nelement() * y_test.element_size()) / (1024 * 1024))
    # )


# %% Define Multitask Model
class ExactMultiGPModel(gpytorch.models.ExactGP):
    """
    Exact Multitask Gaussian Process model for multi-output regression.

    This model simultaneously predicts pressure at multiple network nodes
    using a shared covariance structure.
    """

    def __init__(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        likelihood: gpytorch.likelihoods.Likelihood,
        num_nodes: int,
        rank: int,
    ):
        """
        Initialize the Multitask GP model.

        Args:
            train_x: Training input features.
            train_y: Training target values (multi-output).
            likelihood: GPyTorch likelihood function.
            num_nodes: Number of output tasks (nodes).
            rank: Rank of the multitask kernel (controls task correlation).
        """
        super(ExactMultiGPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.MultitaskMean(
            gpytorch.means.ConstantMean(), num_tasks=num_nodes
        )
        self.covar_module = gpytorch.kernels.MultitaskKernel(
            gpytorch.kernels.MaternKernel(nu=2.5),
            num_tasks=num_nodes,
            rank=rank,
        )

    def forward(
        self, x: torch.Tensor
    ) -> gpytorch.distributions.MultitaskMultivariateNormal:
        """
        Forward pass through the multitask GP model.

        Args:
            x: Input features.

        Returns:
            MultitaskMultivariateNormal distribution with predicted mean and covariance.
        """
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultitaskMultivariateNormal(
            mean_x, covar_x
        )


# %% Train Multitask Model


def train_one_model(
    X_train,
    y_train,
    X_val,
    y_val,
    train_iter,
    lr,
    num_nodes,
    rank=1,
    print_rate=1,
):
    noise_constraint = gpytorch.constraints.GreaterThan(1e-6)

    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=noise_constraint
    )
    model = ExactMultiGPModel(X_train, y_train, likelihood, num_nodes, rank)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    for i in range(train_iter):
        likelihood.train()
        model.train()
        optimizer.zero_grad()
        output = model(X_train)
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


def validate_one_model(model, likelihood, X_val, y_val):
    model.eval()
    likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
        output = model(X_val)
        loss = -mll(output, y_val)
        return loss


def zscore(x, mean, variance):
    return torch.abs(x - mean) / variance


training_iterations = 2

learning_rate = 0.1
model, likelihood = train_one_model(
    X_train,
    y_train,
    X_val,
    y_val,
    training_iterations,
    learning_rate,
    num_nodes=len(nodes),
    rank=2,
    print_rate=5,
)

# predictions = predict(
#     model, likelihood, torch.tensor(X_test, dtype=torch.float32)
# )
