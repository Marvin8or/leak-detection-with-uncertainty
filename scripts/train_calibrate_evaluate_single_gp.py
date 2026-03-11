# -*- coding: utf-8 -*-
"""
Single Node GP Training, Calibration, and Evaluation Pipeline.

This script provides a complete pipeline for training, calibrating, and
evaluating single-node Gaussian Process models. Features include:
- Multiple kernel configurations
- Cross-validation with hyperparameter search
- Calibration metrics (coverage probability, calibration error)
- Comprehensive evaluation on test and leak data
- Binned calibration error analysis

Created on Mon Nov  3 13:07:04 2025
@author: gabri
"""

# %% Imports
import os
import sys
import time
import json
import hashlib
import numpy as np
import matplotlib.pyplot as plt

import torch
import gpytorch

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from tqdm import tqdm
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
leak_start_time = one_month_s + 3 * one_day_s
leak_end_time = sim_duration_s

sampling_rate = int(one_hour_s / timestep_s)
time = np.arange(0, sim_duration_s + timestep_s, timestep_s) / one_hour_s / 24
time_idx = ((time * one_hour_s * 24) / timestep_s).astype(int)

leak_start_time_idx = int(leak_start_time / timestep_s)
leak_end_time_idx = int(leak_end_time / timestep_s)


noleak_data_end_idx = int(noleak_period / timestep_s)
noleak_data_train_idx = int(noleak_data_end_idx * 0.5)
noleak_data_valid_idx = int(noleak_data_end_idx * 0.75)


print(f"len(time_idx): {len(time_idx)}")
print(f"leak_start_time_idx: {leak_start_time_idx}")
print(f"leak_end_time_idx: {leak_end_time_idx}")
print(f"noleak_data_end_idx: {noleak_data_end_idx}")
print(f"noleak_data_train_idx: {noleak_data_train_idx}")
print(f"noleak_data_valid_idx: {noleak_data_valid_idx}")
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
# %%simulation generation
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

# %% Split dataset in no leak (train, val, calib) / leak datasets (test)
# Train/Test NOLEAK

# Get critical timestamps in downsampled data
node_idx = node_name_list.index("22")

# Training and validation
noleak_data_train1 = torch.from_numpy(
    simulation_time_series[:, :noleak_data_train_idx]
)
noleak_data_valid = torch.from_numpy(
    simulation_time_series[:, noleak_data_train_idx:noleak_data_valid_idx]
)


# Training and calibration
noleak_data_train2 = torch.from_numpy(
    simulation_time_series[:, :noleak_data_valid_idx]
)
noleak_data_calib = torch.from_numpy(
    simulation_time_series[:, noleak_data_valid_idx:noleak_data_end_idx]
)

# Training and testing
noleak_data = torch.from_numpy(simulation_time_series[:, :noleak_data_end_idx])
leak_data = torch.from_numpy(simulation_time_series[:, noleak_data_end_idx:])


if True:
    plt.figure()
    plt.title(f"Train|Test split for Node: '{node_name_list[node_idx]}'")
    plt.plot(
        time[:noleak_data_train_idx],
        noleak_data_train1[node_idx, :],
        color="green",
        label="Train",
    )
    plt.plot(
        time[noleak_data_train_idx:noleak_data_valid_idx],
        noleak_data_valid[node_idx, :],
        color="orange",
        label="Validation",
    )
    plt.plot(
        time[noleak_data_valid_idx:noleak_data_end_idx],
        noleak_data_calib[node_idx, :],
        color="brown",
        label="Calibration",
    )
    plt.plot(
        time[noleak_data_end_idx:],
        leak_data[node_idx, :],
        color="blue",
        label="Test",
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
    plt.ylabel("Pressure")
    plt.legend()
    plt.show()


# %% Utlis


class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, kernel):
        super(ExactGPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = kernel

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


def calculate_lag_features_torch(X, lags):
    n = X.size(1)
    features = torch.empty(size=(n - lags, lags))
    targets = torch.empty(size=(n - lags,))
    for ri in range(n - lags):
        features[ri, :] = X[ri : ri + lags]
        targets[ri] = X[ri + lags]
    return features, targets


def calculate_lag_features_torch(X, lags, sampling_rate):
    n = X.size(0)
    features = torch.empty(size=(n - lags, lags))
    targets = torch.empty(size=(n - lags,))
    for ri in range(n - lags):
        features[ri, :] = X[ri : ri + lags]
        targets[ri] = X[ri + lags]

    c_idxs = torch.arange(0, lags, 1)
    r_idxs = torch.arange(0, n - lags, 1)

    downsample_c_idx = c_idxs % sampling_rate == 0
    downsample_r_idx = r_idxs % sampling_rate == 0

    return (
        features[downsample_r_idx, :][:, downsample_c_idx],
        targets[downsample_r_idx],
    )


def build_scaler(data):
    mean = torch.mean(data)
    std = torch.std(data)
    scale = lambda x: (x - mean) / std
    unscale = lambda x: x * std + mean
    return scale, unscale


# def downsample(data, sampling_rate):
#     data_idxs = torch.arange(0, data.size(0), 1)
#     downsample_idx = data_idxs % sampling_rate == 0
#     downsampled_data = torch.clone(data)[downsample_idx]
#     return downsampled_data


# class EarlyStopper:
#     def __init__(self, patience=1, min_delta=0):
#         self.patience = patience
#         self.min_delta = min_delta
#         self.counter = 0
#         self.min_validation_loss = float("inf")

#     def early_stop(self, validation_loss):
#         if validation_loss < self.min_validation_loss:
#             self.min_validation_loss = validation_loss
#             self.counter = 0
#         elif validation_loss > (self.min_validation_loss + self.min_delta):
#             self.counter += 1
#             if self.counter >= self.patience:
#                 return True
#         return False


def calculate_coverage_error(
    data, predicted_means, predicted_stds, confidence_levels=[95]
):
    cv_coverage_errors = []
    cv_empirical_coverages = []
    for confidence_level in confidence_levels:
        zscore = norm.ppf((1 + confidence_level) / 2)
        lower = predicted_means - zscore * predicted_stds
        upper = predicted_means + zscore * predicted_stds
        empirical_coverage = torch.mean(
            (data >= lower) & (data <= upper), dtype=torch.float32
        )
        cv_empirical_coverages.append(empirical_coverage.item())
        coverage_error = torch.abs(empirical_coverage - confidence_level)
        cv_coverage_errors.append(coverage_error.item())
    return cv_empirical_coverages, cv_coverage_errors


def calculate_standardized_residuals(data, predicted_means, predicted_stds):
    return (data - predicted_means) / predicted_stds


def train(X_train, y_train, train_iter, lr, kernel, print_rate=1):
    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    model = ExactGPModel(X_train, y_train, likelihood, kernel)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    train_loss = []
    for i in range(train_iter):
        likelihood.train()
        model.train()
        optimizer.zero_grad()
        output = model(X_train)
        loss = -mll(output, y_train)
        loss.backward()
        train_loss.append(loss.item())
        if print_rate is not None and i % print_rate == 0:
            print(
                "Iter %d/%d - Loss: %.3f   noise: %.3f"
                % (
                    i + 1,
                    train_iter,
                    loss.item(),
                    model.likelihood.noise.item(),
                )
            )
        optimizer.step()

    return train_loss, model, likelihood


def calculate_binned_calibration_error(
    y_true,
    mu_pred,
    sigma_pred,
    n_bins=10,
    confidence_levels=[0.68, 0.95, 0.997],
):
    # --- Step 1: Sort all prediction indices by their predicted uncertainty (sigma) ---
    sorted_indices = np.argsort(sigma_pred)
    n_points = len(y_true)

    # Dictionary to store the final results
    mean_calibration_errors = {}
    detailed_results = {}

    # --- Step 2: Loop through each confidence level (e.g., 68%, 95%, 99.7%) ---
    for conf_level in confidence_levels:
        predicted_coverage = conf_level
        z_score = norm.ppf((1 + predicted_coverage) / 2)

        bin_errors = []
        bin_details = []

        # --- Step 3: Loop through each bin ---
        for i in range(n_bins):
            # Define the start and end indices for the current bin
            start_idx = i * (n_points // n_bins)
            end_idx = (i + 1) * (n_points // n_bins)

            # Handle the last bin to include all remaining points
            if i == n_bins - 1:
                end_idx = n_points

            # Get the indices of the points belonging to this bin
            bin_indices = sorted_indices[start_idx:end_idx]

            # --- Step 4: Extract the data for this specific bin ---
            y_bin = y_true[bin_indices]
            mu_bin = mu_pred[bin_indices]
            sigma_bin = sigma_pred[bin_indices]

            # --- Step 5: For each point in the bin, calculate its prediction interval ---
            lower_bound = mu_bin - z_score * sigma_bin
            upper_bound = mu_bin + z_score * sigma_bin

            # --- Step 6: Check how many points actually fall within their interval ---
            is_inside = (y_bin >= lower_bound) & (y_bin <= upper_bound)

            # --- Step 7: Calculate empirical coverage for this bin ---
            empirical_coverage = torch.mean(is_inside, dtype=torch.float32)

            # --- Step 8: Calculate the absolute error for this bin ---
            error = torch.abs(empirical_coverage - predicted_coverage)
            bin_errors.append(error)

            # Store detailed information for this bin
            bin_details.append(
                {
                    "bin_number": i + 1,
                    "n_points": len(bin_indices),
                    "sigma_range": (
                        sigma_bin.min().item(),
                        sigma_bin.max().item(),
                    ),
                    "predicted_coverage": predicted_coverage,
                    "empirical_coverage": empirical_coverage.item(),
                    "calibration_error": error.item(),
                }
            )

        # --- Step 9: Calculate the average calibration error across all bins ---
        mean_calibration_errors[conf_level] = np.mean(bin_errors)
        detailed_results[conf_level] = bin_details

    return mean_calibration_errors, detailed_results


def validate(model, likelihood, X_val, y_val):
    model.eval()
    likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
        output = model(X_val)

        # Metrics
        loss = -mll(output, y_val)
        # emp_coverage, coverage_errors = calculate_coverage_error(
        #     y_val, output.mean, output.stddev, confidence_levels=[66, 95, 99]
        # )
        (
            mean_calibration_errors,
            detailed_results,
        ) = calculate_binned_calibration_error(
            y_val, output.mean, output.stddev
        )
        standardized_residuals = calculate_standardized_residuals(
            y_val, output.mean, output.stddev
        )
        nlpd = gpytorch.metrics.negative_log_predictive_density(output, y_val)
        return {
            "MLL": loss.item(),
            "NLPD": nlpd.item(),
            # "Empirical coverage": emp_coverage,
            # "Coverage errors": coverage_errors,
            "Mean calibration errors": mean_calibration_errors,
            "Calibration error results": detailed_results,
            "Standardized residuals": standardized_residuals,
        }


class CVInputHasher:
    def __init__(self, **kwargs):
        hyperparameters = kwargs
        self.hyperparameters = hyperparameters
        self.combo_hash = self._generate_hash()

    def _generate_hash(self):
        hyperparameters_str = json.dumps(self.hyperparameters, sort_keys=True)
        return hashlib.md5(hyperparameters_str.encode("utf-8")).hexdigest()

    def details(self):
        return self.combo_hash, self.hyperparameters


def train_val_procedure(
    training_data, validation_data, train_iterations, print_rate
):
    train_scaler, train_unscaler = build_scaler(training_data)

    learning_rates = [0.1, 0.01]
    lags = [75, 100, 150, 200]
    sampling_rates = [2, 4, 8]

    results = {}
    with tqdm(
        total=len(learning_rates) * len(lags) * len(sampling_rates) * 4,
        desc="Cross-validation",
    ) as pbar:
        for lag in lags:
            for srate in sampling_rates:
                X_train, y_train = calculate_lag_features_torch(
                    training_data, lag, srate
                )
                X_valid, y_valid = calculate_lag_features_torch(
                    validation_data, lag, srate
                )
                X_train_scaled = train_scaler(X_train)
                y_train_scaled = train_scaler(y_train)
                X_valid_scaled = train_scaler(X_valid)
                y_valid_scaled = train_scaler(y_valid)
                kernels = [
                    gpytorch.kernels.ScaleKernel(
                        gpytorch.kernels.MaternKernel(
                            nu=2.5, ard_num_dims=X_train_scaled.size(1)
                        )
                    ),
                    gpytorch.kernels.ScaleKernel(
                        gpytorch.kernels.RBFKernel(
                            ard_num_dims=X_train_scaled.size(1)
                        )
                        + gpytorch.kernels.MaternKernel(
                            nu=2.5, ard_num_dims=X_train_scaled.size(1)
                        )
                    ),
                    gpytorch.kernels.MaternKernel(
                        nu=2.5, ard_num_dims=X_train_scaled.size(1)
                    )
                    + gpytorch.kernels.ScaleKernel(
                        gpytorch.kernels.PeriodicKernel(
                            ard_num_dims=X_train_scaled.size(1)
                        )
                    ),
                    gpytorch.kernels.ScaleKernel(
                        gpytorch.kernels.RBFKernel(
                            ard_num_dims=X_train_scaled.size(1)
                        )
                        + gpytorch.kernels.MaternKernel(
                            nu=2.5, ard_num_dims=X_train_scaled.size(1)
                        )
                    )
                    + gpytorch.kernels.ScaleKernel(
                        gpytorch.kernels.PeriodicKernel(
                            ard_num_dims=X_train_scaled.size(1)
                        )
                    ),
                ]
                for k in kernels:
                    for lr in learning_rates:
                        train_loss, trained_model, likelihood = train(
                            X_train_scaled,
                            y_train_scaled,
                            train_iterations,
                            lr,
                            k,
                            print_rate,
                        )

                        cs_input_hasher = CVInputHasher(
                            learning_rate=lr,
                            lags=lag,
                            sampling_rate=srate,
                            kernel=repr(k),
                        )
                        cv_hash, cv_hyperparameters = cs_input_hasher.details()
                        results[cv_hash] = {}

                        validation_results = validate(
                            trained_model,
                            likelihood,
                            X_valid_scaled,
                            y_valid_scaled,
                        )

                        results[cv_hash].update(validation_results)
                        results[cv_hash].update(cv_hyperparameters)
                        results[cv_hash].update({"train_loss": train_loss})

                        time.sleep(0.01)
                        pbar.update(1)

    return results


# %% Training and Validation
train1 = noleak_data_train1[node_idx, :]
valid = noleak_data_valid[node_idx, :]
validation_results = train_val_procedure(
    train1, valid, train_iterations=50, print_rate=None
)
