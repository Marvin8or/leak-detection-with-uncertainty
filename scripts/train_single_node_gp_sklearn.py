# -*- coding: utf-8 -*-
"""
Single Simulation Single Node Gaussian Process Regression Experiment.

This script demonstrates Gaussian Process Regression (GPR) for pressure forecasting
on a single node in a water distribution network. It includes:
- Data generation using WNTR simulations
- Feature engineering with lag features
- GPR model training with scikit-learn
- Evaluation metrics including coverage probability
- Leak detection using uncertainty quantification

Created on Wed Oct  8 13:38:40 2025
@author: gabri
"""
# %% Imports
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple

from tqdm import tqdm
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
)

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from dataset_generation.simulation_generation import (
    generate_single_wntr_Net1_simulation,
)

# %% Constants
timestep_s = 15 * 60
pattern_timestep_s = 3600
one_hour_s = 4 * timestep_s
one_day_s = 24 * one_hour_s
one_week_s = 7 * one_day_s
one_month_s = 30 * one_day_s

sim_duration_s = 3 * one_week_s
noleak_period = 2 * one_week_s
leak_start_time = 2 * one_week_s + 3 * one_day_s
leak_end_time = sim_duration_s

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
noise_level = 0.8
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

time = np.arange(0, sim_duration_s + timestep_s, timestep_s) / 3600 / 24

time_idx = time / timestep_s


leak_start_time_idx = np.argmin(np.abs(time - leak_start_time / 3600 / 24))
leak_end_time_idx = np.argmin(np.abs(time - leak_end_time / 3600 / 24))
noleak_data_end_idx = int((noleak_period) / timestep_s)
noleak_data_train_idx = int(noleak_data_end_idx * 0.8)

# Train/Test NOLEAK
noleak_data_train = simulation_time_series[:, :noleak_data_train_idx]
noleak_data_test = simulation_time_series[
    :, noleak_data_train_idx:noleak_data_end_idx
]

noleak_data = simulation_time_series[:, :noleak_data_end_idx]
leak_data = simulation_time_series[:, noleak_data_end_idx:]


def scale_data(data: np.ndarray, new_min: float, new_max: float) -> np.ndarray:
    """
    Scale data to a specified range using min-max normalization.

    Args:
        data: Input data array to scale.
        new_min: Minimum value of the output range.
        new_max: Maximum value of the output range.

    Returns:
        Scaled data array with values in [new_min, new_max].
    """
    old_min = np.min(data)
    old_max = np.max(data)
    if old_min == old_max:
        return np.full_like(data, new_min)

    scaled_data = (data - old_min) / (old_max - old_min) * (
        new_max - new_min
    ) + new_min
    return scaled_data


if False:
    node_idx = node_name_list.index(node_name)
    plt.figure()
    plt.title(f"Train|Test split for node {node_name}")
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
    plt.xlabel("Time index")
    plt.ylabel("Pressure")
    plt.legend()
    plt.show()


# %% Format data
def calculate_lag_features(X: np.ndarray, lags: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate lag features for time series autoregression.

    Creates sliding window features where each sample uses the previous 'lags'
    time steps as features to predict the next time step.

    Args:
        X: Input time series data (1D array).
        lags: Number of lag features to create.

    Returns:
        Tuple of (features, targets) where:
            - features: Array of shape (n-lags, lags) containing lag features
            - targets: Array of shape (n-lags,) containing target values
    """
    n = len(X)
    features = np.full(shape=(n - lags, lags), fill_value=np.nan)
    targets = np.full(shape=(n - lags), fill_value=np.nan)

    for ri in range(n - lags):
        features[ri, :] = X[ri : ri + lags]
        targets[ri] = X[ri + lags]

    return features, targets


# %% Train GPR model and evaluate on no leak data
from scipy.stats import norm
import time as time_module
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    ExpSineSquared,
    RationalQuadratic,
    WhiteKernel,
)

random_state = 42


def empirical_coverage_probability(
    y_true, y_pred_mean, y_pred_std, confidence_level=0.95
):
    """
    Computes the empirical coverage probability of a Gaussian Process model.

    This function calculates the proportion of true values that fall within the
    predicted confidence interval. A well-calibrated model should have a coverage
    probability close to the specified confidence level.

    Args:
        y_true (np.ndarray): The true target values.
        y_pred_mean (np.ndarray): The predicted mean values from the GP.
        y_pred_std (np.ndarray): The predicted standard deviation values from the GP.
        confidence_level (float, optional): The desired confidence level for the
                                           interval (e.g., 0.95 for a 95% interval).
                                           Defaults to 0.95.

    Returns:
        float: The empirical coverage probability, a value between 0 and 1.
    """
    # Ensure inputs are numpy arrays
    y_true = np.asarray(y_true).ravel()
    y_pred_mean = np.asarray(y_pred_mean).ravel()
    y_pred_std = np.asarray(y_pred_std).ravel()

    # Calculate the z-score for the desired confidence level
    # (e.g., 1.96 for 95% confidence)
    z_score = norm.ppf(0.5 + confidence_level / 2.0)

    # Determine the lower and upper bounds of the confidence interval
    lower_bound = y_pred_mean - z_score * y_pred_std
    upper_bound = y_pred_mean + z_score * y_pred_std

    # Check which true values fall within the interval
    is_within_interval = (y_true >= lower_bound) & (y_true <= upper_bound)

    # Compute the proportion of points that are within the interval
    coverage = np.mean(is_within_interval)

    return coverage


class LOFP:
    """
    Last Observation Forward Persistence (LOFP) baseline model.

    A simple baseline that predicts the next value as the last observed value.
    Used for comparison with more sophisticated models.
    """

    def __init__(self):
        """Initialize the LOFP model."""
        self._model = lambda x: x[1:]

    def __repr__(self) -> str:
        """Return string representation of the model."""
        return "Last Observation Forward Persistance (LOFP)"

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict next values using last observation.

        Args:
            X: Input time series data.

        Returns:
            Predicted values (shifted input by one time step).
        """
        return self._model(X)


node_idx = node_name_list.index(node_name)
X_train, X_test = (
    time[:noleak_data_train_idx].reshape(-1, 1),
    time[noleak_data_train_idx:noleak_data_end_idx].reshape(-1, 1),
)
y_train, y_test = (
    simulation_time_series[node_idx, :noleak_data_train_idx].reshape(-1, 1),
    simulation_time_series[
        node_idx, noleak_data_train_idx:noleak_data_end_idx
    ].reshape(-1, 1),
)

y_train_mean = np.mean(y_train)
basic_kernel = ExpSineSquared(
    length_scale=1.0, periodicity=1.0, periodicity_bounds="fixed"
) + WhiteKernel(noise_level=0.1)


intermediate_kernel = (
    ExpSineSquared(
        length_scale=1.0, periodicity=1.0, periodicity_bounds="fixed"
    )
    + ExpSineSquared(
        length_scale=5.0, periodicity=7.0, periodicity_bounds="fixed"
    )
    # + RationalQuadratic(length_scale=1.0, alpha=0.5)
    + WhiteKernel(noise_level=0.5)
)

advanced_kernel = (
    ExpSineSquared(
        length_scale=1.0, periodicity=1.0, periodicity_bounds="fixed"
    )
    + ExpSineSquared(
        length_scale=5.0,
        periodicity=7.0,
        periodicity_bounds="fixed",
    )
    + RationalQuadratic(length_scale=1.0, alpha=1)
    + WhiteKernel(noise_level=0.1)
)
kernel = advanced_kernel
title = "Advanced kernel"
print(f"Evaluating kernel: {kernel=}\n")
gaussian_process = GaussianProcessRegressor(
    kernel=kernel, normalize_y=False, random_state=random_state
)
t_start = time_module.time()
gaussian_process.fit(X_train, y_train - y_train_mean)
t_end = time_module.time()
print("Kernel:")
print(gaussian_process.kernel_)

mean_y_pred, std_y_pred = gaussian_process.predict(X_test, return_std=True)
mean_y_pred += y_train_mean

print(f"MSE: {mean_squared_error(mean_y_pred, y_test)}")
print(
    f"MSE(LOFP): {mean_squared_error(np.array([y_train[-1], *y_test[:-1]]), y_test)}"
)
print(
    f"ECP: {empirical_coverage_probability(y_test, mean_y_pred, std_y_pred)}"
)
print(f"Train time: {t_end - t_start}s")


plt.figure()
plt.title(title)
plt.plot(X_train, y_train, color="blue", label="Training data")
plt.plot(X_test, y_test, color="orange", label="Test data")
plt.plot(X_test, mean_y_pred, color="red", label="Mean prediction")
plt.fill_between(
    X_test.ravel(),
    mean_y_pred - 1.96 * std_y_pred,
    mean_y_pred + 1.96 * std_y_pred,
    color="tab:grey",
    alpha=0.2,
    label="Confidence interval: 95%",
)
plt.ylabel("Pressure [psi]")
plt.xlabel("Time [d]")
plt.legend()
plt.grid()
plt.show()

# %% Train on no leak data, predict uncertainty on leak data


def zscore(x: np.ndarray, mean: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """
    Calculate z-score (standardized residual).

    Args:
        x: Observed values.
        mean: Predicted mean values.
        variance: Predicted variance values.

    Returns:
        Z-scores: (x - mean) / sqrt(variance)
    """
    return (x - mean) / np.sqrt(variance)


node_idx = node_name_list.index(node_name)
X_train, X_test = (
    time[:noleak_data_end_idx].reshape(-1, 1),
    time[noleak_data_end_idx:].reshape(-1, 1),
)
y_train, y_test = (
    simulation_time_series[node_idx, :noleak_data_end_idx].reshape(-1, 1),
    simulation_time_series[node_idx, noleak_data_end_idx:].reshape(-1, 1),
)

y_train_mean = np.mean(y_train)
# kernel = intermediate_kernel
# title = "Intermediate kernel"
print(f"Evaluating kernel: {kernel=}\n")
gaussian_process = GaussianProcessRegressor(
    kernel=kernel, normalize_y=False, random_state=random_state
)

start = time_module.time()
gaussian_process.fit(X_train, y_train - y_train_mean)
end = time_module.time()

print(f"Fitting elapsed time: {end - start}s")
print("Kernel:")
print(gaussian_process.kernel_)

mean_y_pred, std_y_pred = gaussian_process.predict(X_test, return_std=True)
mean_y_pred += y_train_mean

fig, axs = plt.subplots(2, 1, sharex=True)
leak_start_idx = np.argmin(np.abs(X_test - leak_start_time / 3600 / 24))
leak_end_idx = np.argmin(np.abs(X_test - leak_end_time / 3600 / 24))
axs[0].set_title(title)
axs[0].axvspan(
    X_test[leak_start_idx][0],
    X_test[leak_end_idx][0],
    color="green",
    label="Leak start-end",
    alpha=0.1,
)
axs[0].fill_between(
    X_test.ravel(),
    mean_y_pred - 1.96 * std_y_pred,
    mean_y_pred + 1.96 * std_y_pred,
    color="tab:grey",
    alpha=0.2,
    label="Confidence interval: 95%",
)
axs[0].fill_between(
    X_test.ravel(),
    mean_y_pred
    - zscore(np.squeeze(y_test), mean_y_pred, np.sqrt(std_y_pred))
    * std_y_pred,
    mean_y_pred
    + zscore(np.squeeze(y_test), mean_y_pred, np.sqrt(std_y_pred))
    * std_y_pred,
    color="tab:red",
    alpha=0.2,
    label="zscore",
)
axs[0].plot(X_test, y_test, color="blue", label="Ground truth")
axs[0].plot(X_test, mean_y_pred, color="orange", label="Predicted mean")

axs[1].plot(
    X_test,
    zscore(np.squeeze(y_test), mean_y_pred, np.sqrt(std_y_pred)),
    color="gray",
    label="zscores difference",
)

axs[0].set_ylabel("Pressure [psi]")
axs[1].set_xlabel("Time [d]")
axs[0].legend()
axs[1].legend()
axs[0].grid()
axs[1].grid()
