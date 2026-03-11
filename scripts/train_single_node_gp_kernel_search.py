# -*- coding: utf-8 -*-
"""
GPyTorch Single Simulation Single Node Gaussian Process Regression.

This script implements comprehensive Gaussian Process Regression using GPyTorch
for pressure forecasting in water distribution networks. Features include:
- Autoregressive feature engineering with lag and FFT features
- Extensive kernel experimentation and hyperparameter search
- Model calibration and uncertainty quantification
- Binned calibration error calculation
- Multi-level kernel search (basic and advanced combinations)
- Evaluation on both no-leak and leak scenarios

Created on Mon Oct 20 14:07:05 2025
@author: gabri
"""
# %% Imports
import os
import sys
import json
import torch
import hashlib
import inspect
import gpytorch
import warnings
from typing import Tuple, Dict, List, Optional, Any

import numpy as np
import matplotlib.pyplot as plt

from gpytorch.kernels import (
    # Standard Kernels that do not need initialization parameters
    CosineKernel,
    ConstantKernel,
    LinearKernel,
    MaternKernel,
    PeriodicKernel,
    RBFKernel,
    RQKernel,
    # Standard Kernels that need initialization parameters
    CylindricalKernel,
    PiecewisePolynomialKernel,
    PolynomialKernelGrad,
    PolynomialKernel,
    SpectralDeltaKernel,
    SpectralMixtureKernel,
    # Composition Decoration
    ScaleKernel,
    AdditiveKernel,
    ProductKernel,
)

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from tqdm import tqdm
from time import sleep
from scipy.stats import norm
from sklearn.decomposition import PCA
from dataset_generation.simulation_generation import (
    generate_single_wntr_Net1_simulation,
)
from itertools import combinations, combinations_with_replacement
from sklearn.metrics import mean_squared_error, mean_absolute_error

# %% Constants


one_hour_s = 3600
one_day_s = 24 * one_hour_s
one_week_s = 7 * one_day_s
one_month_s = 30 * one_day_s

timestep_s = one_hour_s
pattern_timestep_s = 2 * one_hour_s

sim_duration_s = one_month_s + one_week_s
noleak_period = one_month_s

leak_start_time = one_month_s + 4 * one_day_s
leak_end_time = sim_duration_s

# sampling_rate = int(one_hour_s / timestep_s)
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
# print(f"sampling_rate: {sampling_rate}")

default_Net1_daily_pattern = [
    1.0,
    1.2,
    1.4,
    1.6,
    1.4,
    1.2,
    1.0,
    0.8,
    0.6,
    0.4,
    0.6,
    0.8,
]
# pattern_name = "default_Net1_daily_pattern"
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
noise_level = 0.1
quantity = "pressure"

tank_controls = [
    {
        "low": {
            "initial_level_frac": 0.55,
            "low_level_frac": 0.4,
            "high_level_frac": 0.7,
        }
    }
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

node_idx = node_name_list.index("22")
noleak_data_train_1 = torch.from_numpy(
    simulation_time_series[:, :noleak_data_train_idx]
)
noleak_data_valid = torch.from_numpy(
    simulation_time_series[:, noleak_data_train_idx:noleak_data_valid_idx]
)
noleak_data_train_2 = torch.from_numpy(
    simulation_time_series[:, :noleak_data_valid_idx]
)
noleak_data_test = torch.from_numpy(
    simulation_time_series[:, noleak_data_valid_idx:noleak_data_end_idx]
)

noleak_data = torch.from_numpy(simulation_time_series[:, :noleak_data_end_idx])
leak_data = torch.from_numpy(simulation_time_series[:, noleak_data_end_idx:])


if True:
    plt.figure()
    plt.title(f"Train|Test split for Node: '{node_name_list[node_idx]}'")
    plt.plot(
        time[:noleak_data_train_idx],
        noleak_data_train_1[node_idx, :],
        color="blue",
        label="Train no leak data",
    )
    plt.plot(
        time[noleak_data_train_idx:noleak_data_valid_idx],
        noleak_data_valid[node_idx, :],
        color="orange",
        label="Validation no leak data",
    )
    plt.plot(
        time[noleak_data_valid_idx:noleak_data_end_idx],
        noleak_data_test[node_idx, :],
        color="red",
        label="Test no leak data",
    )
    plt.plot(
        time[noleak_data_end_idx:],
        leak_data[node_idx, :],
        color="purple",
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


# %% Utils
def calculate_lag_features_torch(
    X: torch.Tensor, lags: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Calculate lag features for time series autoregression using PyTorch.

    Creates sliding window features where each sample uses the previous 'lags'
    time steps as features to predict the next time step.

    Args:
        X: Input time series tensor (1D).
        lags: Number of lag features to create.

    Returns:
        Tuple of (features, targets) where:
            - features: Tensor of shape (n-lags, lags) containing lag features
            - targets: Tensor of shape (n-lags,) containing target values
    """
    n = X.size(0)
    features = torch.empty(size=(n - lags, lags), dtype=torch.float32)
    targets = torch.empty(size=(n - lags,), dtype=torch.float32)
    for ri in range(n - lags):
        features[ri, :] = X[ri : ri + lags]
        targets[ri] = X[ri + lags]

    return features, targets


def calculate_fft_features(
    X: torch.Tensor, lags: int, num_fft_features: int = 3
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Calculate FFT-based features for time series forecasting.

    Extracts frequency domain features by computing the FFT of sliding windows
    and selecting the top frequency components by magnitude.

    Args:
        X: Input time series tensor (1D).
        lags: Window size for FFT computation.
        num_fft_features: Number of top frequency components to extract.

    Returns:
        Tuple of (features, targets) where:
            - features: Tensor of shape (n-lags, num_fft_features) with FFT features
            - targets: Tensor of shape (n-lags,) containing target values
    """
    n = X.size(0)
    features = torch.empty(
        size=(n - lags, num_fft_features), dtype=torch.float32
    )
    targets = torch.empty(size=(n - lags,), dtype=torch.float32)
    for ri in range(n - lags):
        # Compute FFT and sort by magnitude (descending)
        rfft_values, _ = torch.sort(
            torch.abs(torch.fft.rfft(X[ri : ri + lags])), descending=True
        )
        features[ri, :] = rfft_values[:num_fft_features]
        targets[ri] = X[ri + lags]

    return features, targets


# %% Format data
lags = 48
num_fft_features = 10
X_train_1, y_train_1 = calculate_fft_features(
    noleak_data_train_1[node_idx, :], lags, num_fft_features
)
X_val, y_val = calculate_fft_features(
    noleak_data_valid[node_idx, :], lags, num_fft_features
)

target_train_1_mean = torch.mean(y_train_1)
# Mean centering the targets
y_train_1 = y_train_1 - target_train_1_mean
y_val = y_val - target_train_1_mean


# %% Initialize noise variance, signal variance and lengthscales
def get_init_noise_variance(sv, k):
    return sv / (k**2)


def get_init_lscale(x, lam):
    return torch.sqrt(torch.var(x)) / lam


signal_variance = torch.var(y_train_1)
k = 100
l = 5
noise_variance = get_init_noise_variance(signal_variance, k)
init_lscale = get_init_lscale(X_train_1, l)

# %% Search Kernels


def calculate_standardized_residuals(
    data: torch.Tensor,
    predicted_means: torch.Tensor,
    predicted_stds: torch.Tensor,
) -> torch.Tensor:
    """
    Calculate standardized residuals (z-scores).

    Args:
        data: Observed values.
        predicted_means: Predicted mean values.
        predicted_stds: Predicted standard deviation values.

    Returns:
        Standardized residuals: (data - predicted_means) / predicted_stds
    """
    return (data - predicted_means) / predicted_stds


def calculate_binned_calibration_error(
    y_true: torch.Tensor,
    mu_pred: torch.Tensor,
    sigma_pred: torch.Tensor,
    n_bins: int = 10,
    confidence_levels: List[float] = [0.68, 0.95, 0.97],
) -> Tuple[Dict[float, float], Dict[float, List[Dict[str, Any]]]]:
    """
    Calculate binned calibration error for uncertainty quantification.

    This function evaluates how well-calibrated the model's uncertainty estimates
    are by binning predictions by their uncertainty level and comparing empirical
    coverage to predicted coverage for each bin.

    Args:
        y_true: True target values.
        mu_pred: Predicted mean values.
        sigma_pred: Predicted standard deviation values.
        n_bins: Number of bins to use for calibration (default: 10).
        confidence_levels: List of confidence levels to evaluate (default: [0.68, 0.95, 0.97]).

    Returns:
        Tuple of (mean_calibration_errors, detailed_results) where:
            - mean_calibration_errors: Dict mapping confidence level to mean error
            - detailed_results: Dict mapping confidence level to list of bin details
    """
    # Sort all prediction indices by their predicted uncertainty (sigma)
    sorted_indices = np.argsort(sigma_pred)
    n_points = len(y_true)

    # Dictionary to store the final results
    mean_calibration_errors = {}
    detailed_results = {}

    # Loop through each confidence level (e.g., 68%, 95%, 99.7%)
    for conf_level in confidence_levels:
        predicted_coverage = conf_level
        z_score = norm.ppf((1 + predicted_coverage) / 2)

        bin_errors = []
        bin_details = []

        # Loop through each bin
        for i in range(n_bins):
            # Define the start and end indices for the current bin
            start_idx = i * (n_points // n_bins)
            end_idx = (i + 1) * (n_points // n_bins)

            # Handle the last bin to include all remaining points
            if i == n_bins - 1:
                end_idx = n_points

            # Get the indices of the points belonging to this bin
            bin_indices = sorted_indices[start_idx:end_idx]

            # Extract the data for this specific bin
            y_bin = y_true[bin_indices]
            mu_bin = mu_pred[bin_indices]
            sigma_bin = sigma_pred[bin_indices]

            # For each point in the bin, calculate its prediction interval
            lower_bound = mu_bin - z_score * sigma_bin
            upper_bound = mu_bin + z_score * sigma_bin

            # Check how many points actually fall within their interval
            is_inside = (y_bin >= lower_bound) & (y_bin <= upper_bound)

            # Calculate empirical coverage for this bin
            empirical_coverage = torch.mean(is_inside, dtype=torch.float32)

            # Calculate the absolute error for this bin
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

        # Calculate the average calibration error across all bins
        mean_calibration_errors[conf_level] = np.mean(bin_errors)
        detailed_results[conf_level] = bin_details

    return mean_calibration_errors, detailed_results


class ExactGPModel(gpytorch.models.ExactGP):
    """
    Exact Gaussian Process model for regression.

    This class implements an exact GP model with a constant mean function
    and a configurable covariance kernel.
    """

    def __init__(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        likelihood: gpytorch.likelihoods.Likelihood,
        kernel: gpytorch.kernels.Kernel,
    ):
        """
        Initialize the ExactGP model.

        Args:
            train_x: Training input features.
            train_y: Training target values.
            likelihood: GPyTorch likelihood function.
            kernel: GPyTorch covariance kernel.
        """
        super(ExactGPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = kernel

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        """
        Forward pass through the GP model.

        Args:
            x: Input features.

        Returns:
            MultivariateNormal distribution with predicted mean and covariance.
        """
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


def train(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    train_iter: int,
    lr: float,
    kernel: gpytorch.kernels.Kernel,
    noise_prior: gpytorch.priors.Prior,
    noise_constraint: gpytorch.constraints.Constraint,
    print_rate: Optional[int] = 1,
    likelihood: Optional[gpytorch.likelihoods.Likelihood] = None,
) -> Tuple[List[float], ExactGPModel, gpytorch.likelihoods.Likelihood]:
    """
    Train an Exact GP model.

    Args:
        X_train: Training input features.
        y_train: Training target values.
        train_iter: Number of training iterations.
        lr: Learning rate for optimizer.
        kernel: GPyTorch covariance kernel.
        noise_prior: Prior distribution for noise variance.
        noise_constraint: Constraint for noise variance.
        print_rate: Frequency of printing training progress (None to disable).
        likelihood: Optional likelihood function (creates new one if None).

    Returns:
        Tuple of (train_loss, trained_model, likelihood) where:
            - train_loss: List of training losses per iteration
            - trained_model: Trained GP model
            - likelihood: Likelihood function used
    """
    # likelihood = gpytorch.likelihoods.FixedNoiseGaussianLikelihood(
    #     noise=noise_prior.loc
    # )
    if likelihood is None:
        likelihood = gpytorch.likelihoods.GaussianLikelihood(
            noise_prior=noise_prior, noise_constraint=noise_constraint
        )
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


def validate(
    model: ExactGPModel,
    likelihood: gpytorch.likelihoods.Likelihood,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
) -> Dict[str, Any]:
    """
    Validate a trained GP model on validation data.

    Computes various metrics including marginal log likelihood, negative log
    predictive density, calibration errors, and standardized residuals.

    Args:
        model: Trained GP model.
        likelihood: Likelihood function.
        X_val: Validation input features.
        y_val: Validation target values.

    Returns:
        Dictionary containing validation metrics:
            - MLL: Marginal log likelihood
            - NLPD: Negative log predictive density
            - Mean calibration errors: Dict of calibration errors by confidence level
            - Calibration error results: Detailed bin-level calibration results
            - Standardized residuals: Standardized prediction residuals
    """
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
            y_val, output.mean, output.stddev, n_bins=3
        )
        standardized_residuals = calculate_standardized_residuals(
            y_val, output.mean, output.stddev
        )
        nlpd = gpytorch.metrics.negative_log_predictive_density(output, y_val)
        return {
            "MLL": loss.item(),
            "NLPD": nlpd.item(),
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
    training_data,
    validation_data,
    kernels,
    train_iterations,
    noise_prior_loc,
    noise_prior_scale,
    noise_constraint,
    print_rate,
):
    noise_prior = gpytorch.priors.NormalPrior(
        loc=noise_prior_loc, scale=noise_prior_scale
    )
    noise_constraint = gpytorch.constraints.GreaterThan(noise_constraint)
    X_train, y_train = training_data
    X_val, y_val = validation_data
    results_details = {}
    results_models = {}
    skipped_kernels = 0
    with tqdm(
        total=len(kernels),
        desc="Cross-validation",
    ) as pbar:
        for i, k in enumerate(kernels):
            try:
                train_loss, trained_model, likelihood = train(
                    X_train,
                    y_train,
                    train_iter=train_iterations,
                    lr=0.1,
                    kernel=k,
                    noise_prior=noise_prior,
                    noise_constraint=noise_constraint,
                    print_rate=print_rate,
                )
            except (RuntimeError, Warning):
                skipped_kernels += 1
                sleep(0.01)
                pbar.update(1)
                continue

            try:
                validation_results = validate(
                    trained_model,
                    likelihood,
                    X_val,
                    y_val,
                )
            except (RuntimeError, Warning):
                skipped_kernels += 1
                sleep(0.01)
                pbar.update(1)
                continue

            cs_input_hasher = CVInputHasher(
                k_idx=i,
                # random_integer=np.random.randint(-10_000, 10_000),
                kernel=repr(k),
            )
            cv_hash, cv_hyperparameters = cs_input_hasher.details()

            if cv_hash in results_details.keys():
                print("Hash already exists!!!")

            results_details[cv_hash] = {}
            results_details[cv_hash].update(validation_results)
            results_details[cv_hash].update(cv_hyperparameters)
            results_details[cv_hash].update({"train_loss": train_loss})
            results_models[cv_hash] = {
                "model": trained_model,
                "likelihood": likelihood,
            }

            sleep(0.01)
            pbar.update(1)

    return skipped_kernels, results_details, results_models


def basic_combinations(
    k1_obj,
    k2_obj,
    signal_variance_prior,
):
    result = []

    # A + B
    result.append(AdditiveKernel(k1_obj, k2_obj))

    # A * B
    result.append(ProductKernel(k1_obj, k2_obj))

    # S(A + B)
    result.append(
        ScaleKernel(
            AdditiveKernel(k1_obj, k2_obj),
            outputscale_prior=signal_variance_prior,
        )
    )

    # S(A * B)
    result.append(
        ScaleKernel(
            ProductKernel(k1_obj, k2_obj),
            outputscale_prior=signal_variance_prior,
        )
    )

    # S*A + B
    result.append(
        AdditiveKernel(
            ScaleKernel(k1_obj, outputscale_prior=signal_variance_prior),
            k2_obj,
        )
    )

    # A + S*B
    result.append(
        AdditiveKernel(
            k1_obj,
            ScaleKernel(k2_obj, outputscale_prior=signal_variance_prior),
        )
    )

    return result


def generate_basic_noinit_combinations(
    ard_num_dims, lengthscale_prior, signal_variance_prior
):
    kernels = {
        "CosineKernel": CosineKernel,
        "ConstantKernel": ConstantKernel,
        "LinearKernel": LinearKernel,
        "MaternKernel_05": MaternKernel,
        "MaternKernel_15": MaternKernel,
        "MaternKernel_25": MaternKernel,
        "PeriodicKernel": PeriodicKernel,
        "RBFKernel": RBFKernel,
        "RQKernel": RQKernel,
    }

    kernel_combination_pairs = combinations_with_replacement(
        kernels.keys(), r=2
    )

    all_kernel_combinations = []
    for pair in kernel_combination_pairs:
        k1_name, k2_name = pair
        k1 = kernels[k1_name]
        k2 = kernels[k2_name]

        if k1_name == "ConstantKernel":
            k1_instance = k1()
        elif k1_name == "MaternKernel_05":
            k1_instance = k1(nu=0.5, ard_num_dims=ard_num_dims)
        elif k1_name == "MaternKernel_15":
            k1_instance = k1(nu=1.5, ard_num_dims=ard_num_dims)
        elif k1_name == "MaternKernel_25":
            k1_instance = k1(nu=2.5, ard_num_dims=ard_num_dims)
        elif "lengthscale_prior" in [
            key
            for key in inspect.signature(k1.__init__).parameters.keys()
            if key not in ["self", "args", "kwargs"]
        ]:
            k1_instance = k1(
                lengthscale_prior=lengthscale_prior, ard_num_dims=ard_num_dims
            )
        else:
            k1_instance = k1(ard_num_dims=ard_num_dims)

        if k2_name == "ConstantKernel":
            k2_instance = k2()
        elif k2_name == "MaternKernel_05":
            k2_instance = k2(nu=0.5, ard_num_dims=ard_num_dims)
        elif k2_name == "MaternKernel_15":
            k2_instance = k2(nu=1.5, ard_num_dims=ard_num_dims)
        elif k2_name == "MaternKernel_25":
            k2_instance = k2(nu=2.5, ard_num_dims=ard_num_dims)
        elif "lengthscale_prior" in [
            key
            for key in inspect.signature(k2.__init__).parameters.keys()
            if key not in ["self", "args", "kwargs"]
        ]:
            k2_instance = k2(
                lengthscale_prior=lengthscale_prior, ard_num_dims=ard_num_dims
            )
        else:
            k2_instance = k2(ard_num_dims=ard_num_dims)

        all_kernel_combinations.extend(
            basic_combinations(k1_instance, k2_instance, signal_variance_prior)
        )

    return all_kernel_combinations


def generate_additional_noinit_combinations(
    base_kernel, ard_num_dims, lengthscale_prior, signal_variance_prior
):
    kernels = {
        "CosineKernel": CosineKernel,
        "ConstantKernel": ConstantKernel,
        "LinearKernel": LinearKernel,
        "MaternKernel_05": MaternKernel,
        "MaternKernel_15": MaternKernel,
        "MaternKernel_25": MaternKernel,
        "PeriodicKernel": PeriodicKernel,
        "RBFKernel": RBFKernel,
        "RQKernel": RQKernel,
    }

    kernel_combination_pairs = [
        (base_kernel, additional_kernel) for additional_kernel in kernels
    ]

    all_kernel_combinations = []
    for pair in kernel_combination_pairs:
        k1_instance, k2_name = pair
        k2 = kernels[k2_name]

        if k2_name == "ConstantKernel":
            k2_instance = k2()
        elif k2_name == "MaternKernel_05":
            k2_instance = k2(nu=0.5, ard_num_dims=ard_num_dims)
        elif k2_name == "MaternKernel_15":
            k2_instance = k2(nu=1.5, ard_num_dims=ard_num_dims)
        elif k2_name == "MaternKernel_25":
            k2_instance = k2(nu=2.5, ard_num_dims=ard_num_dims)
        elif "lengthscale_prior" in [
            key
            for key in inspect.signature(k2.__init__).parameters.keys()
            if key not in ["self", "args", "kwargs"]
        ]:
            k2_instance = k2(
                lengthscale_prior=lengthscale_prior, ard_num_dims=ard_num_dims
            )
        else:
            k2_instance = k2(ard_num_dims=ard_num_dims)

        all_kernel_combinations.extend(
            basic_combinations(k1_instance, k2_instance, signal_variance_prior)
        )

    return all_kernel_combinations


def n_best_combinations(val_results, n=3):
    best_combinations = {}
    skip_hashes = []
    for _ in range(n):
        best_nlpd = np.inf
        best_68_coverage = np.inf
        best_95_coverage = np.inf
        best_97_coverage = np.inf
        best_hash = None
        best_model = None
        for k, v in val_results.items():
            if k not in skip_hashes:
                if (
                    v["NLPD"] < best_nlpd
                    and v["Mean calibration errors"][0.68] <= best_68_coverage
                    and v["Mean calibration errors"][0.95] <= best_95_coverage
                    and v["Mean calibration errors"][0.97] <= best_97_coverage
                ):
                    best_hash = k
                    best_model = v
                    best_nlpd = best_model["NLPD"]
                    best_68_coverage = v["Mean calibration errors"][0.68]
                    best_95_coverage = v["Mean calibration errors"][0.95]
                    best_97_coverage = v["Mean calibration errors"][0.97]
        best_combinations[best_hash] = best_model
        skip_hashes.append(best_hash)

    return best_combinations


ARD = num_fft_features
if True:
    lscale_prior = gpytorch.priors.NormalPrior(loc=init_lscale, scale=1)
    signal_variance_prior = gpytorch.priors.NormalPrior(
        loc=signal_variance, scale=1
    )
    kernels2try = generate_basic_noinit_combinations(
        ard_num_dims=ARD,
        lengthscale_prior=lscale_prior,
        signal_variance_prior=signal_variance_prior,
    )

    (
        num_skipped_kernels,
        val_results_details,
        val_results_models,
    ) = train_val_procedure(
        training_data=(
            X_train_1,
            y_train_1,
        ),
        validation_data=(X_val, y_val),
        kernels=kernels2try,
        train_iterations=15,
        noise_prior_loc=noise_level,
        noise_prior_scale=0.01,
        noise_constraint=1e-3,
        print_rate=None,
    )

    print(
        f"\nSkipped|Processed|Total: {num_skipped_kernels}|{len(val_results_details)}|{len(kernels2try)}"
    )

    best_combos = n_best_combinations(val_results_details, n=5)
    best_models = {
        h: m for h, m in val_results_models.items() if h in best_combos.keys()
    }
    # for k, v in best_models.items():
    #     print(f"\nhash: {k}")
    #     print(f"\n{v.covar_module}")
    #     for param, value in v.state_dict().items():
    #         print(f"{param}   {value}")

# %% Kernel search lvl 2
if True:
    lscale_prior = gpytorch.priors.NormalPrior(loc=init_lscale, scale=1)
    signal_variance_prior = gpytorch.priors.NormalPrior(
        loc=signal_variance, scale=0.1
    )
    kernels2try = generate_additional_noinit_combinations(
        best_models["6f6d296c62b5614127927d27b60db898"]["model"].covar_module,
        ard_num_dims=ARD,
        lengthscale_prior=lscale_prior,
        signal_variance_prior=signal_variance_prior,
    )

    (
        num_skipped_kernels,
        val_results_details,
        val_results_models,
    ) = train_val_procedure(
        training_data=(
            X_train_1,
            y_train_1,
        ),
        validation_data=(X_val, y_val),
        kernels=kernels2try,
        train_iterations=15,
        noise_prior_loc=noise_level,
        noise_prior_scale=0.01,
        noise_constraint=1e-3,
        print_rate=None,
    )

    print(
        f"\nSkipped|Processed|Total: {num_skipped_kernels}|{len(val_results_details)}|{len(kernels2try)}"
    )

    best_combos_2 = n_best_combinations(val_results_details, n=5)
    best_models_2 = {
        h: m
        for h, m in val_results_models.items()
        if h in best_combos_2.keys()
    }

# %% Visualize standardized residuals
for model_details in best_combos.values():
    indices = np.arange(model_details["Standardized residuals"].shape[0])
    plt.figure()
    plt.title(
        f"NLPD: {model_details['NLPD']}, CE: {model_details['Mean calibration errors']}"
    )
    plt.scatter(indices, model_details["Standardized residuals"], color="blue")
    # plt.legend()

# %% Train on all noleak data

X_train_2, y_train_2 = calculate_fft_features(
    noleak_data_train_2[node_idx, :], lags, num_fft_features
)
X_test, y_test = calculate_fft_features(
    noleak_data_test[node_idx, :], lags, num_fft_features
)

target_train_2_mean = torch.mean(y_train_2)
# Mean centering the targets
y_train_2 = y_train_2 - target_train_2_mean
y_test = y_test - target_train_2_mean
kernel = best_models_2["9d87cc14448dc6166e65314aba1f02e8"][
    "model"
].covar_module
likelihood = best_models_2["9d87cc14448dc6166e65314aba1f02e8"]["likelihood"]

noise_prior = gpytorch.priors.NormalPrior(loc=noise_level, scale=0.01)
noise_constraint = gpytorch.constraints.GreaterThan(1e-3)
train_loss, model, likelihood = train(
    X_train=X_train_2,
    y_train=y_train_2,
    train_iter=10,
    lr=0.1,
    kernel=kernel,
    noise_prior=noise_prior,
    noise_constraint=noise_constraint,
    likelihood=likelihood,
)
test_validation_results = validate(model, likelihood, X_test, y_test)

# %% Estimate unceranties on leak data


def predict_one_node(model, likelihood, x_test_data):
    model.eval()
    likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        pred = likelihood(model(x_test_data))
        return pred


def zscore(x, mean, variance):
    return torch.abs(x - mean) / variance


X_train, y_train = calculate_fft_features(
    noleak_data[node_idx, :], lags, num_fft_features
)
X_test, y_test = calculate_fft_features(
    leak_data[node_idx, :], lags, num_fft_features
)

target_train_mean = torch.mean(y_train)
# Mean centering the targets
# y_train = y_train - target_train_mean
# y_test = y_test - target_train_mean

node_model = best_models_2["9d87cc14448dc6166e65314aba1f02e8"]["model"]
likelihood = best_models_2["9d87cc14448dc6166e65314aba1f02e8"]["likelihood"]
preds = predict_one_node(node_model, likelihood, X_test)

log_prob = preds.log_prob(y_test)

neg_log_prob = -log_prob
std_res = zscore(y_test.squeeze(), preds.mean, preds.variance)


preds_mean_real = preds.mean + target_train_mean


lower, upper = preds.confidence_region()
lower_real = lower + target_train_mean
upper_real = upper + target_train_mean

# hi = inverse_scale(
#     preds.mean + std_res * preds.stddev,
#     train_mean[node_idx],
#     train_std[node_idx],
# )
# lo = inverse_scale(
#     preds.mean - std_res * preds.stddev,
#     train_mean[node_idx],
#     train_std[node_idx],
# )


if True:
    f, ax = plt.subplots(1, 1, figsize=(10, 8))
    ax.set_title("Node: 22")
    # leak_start_idx = np.argmin(
    #     np.abs(X_test_time - leak_start_time / one_hour_s / 24)
    # )
    # leak_end_idx = np.argmin(
    #     np.abs(X_test_time - leak_end_time / one_hour_s / 24)
    # )

    ax.plot(
        preds_mean_real.squeeze().numpy(),
        "r",
        label="Predictive mean",
    )
    ax.plot(
        y_test.squeeze().numpy(),
        "b",
        label="Ground Truth",
    )
#     ax[0].fill_between(
#         X_test_time,
#         lo.squeeze().numpy(),
#         hi.squeeze().numpy(),
#         alpha=0.5,
#         label="Uncertainty",
#     )
#     ax[1].plot(
#         X_test_time,
#         neg_log_prob.numpy(),
#         "k",
#         alpha=0.5,
#         label="NLPD",
#     )
#     ax[2].plot(
#         X_test_time,
#         std_res.numpy(),
#         "k",
#         alpha=0.5,
#         label="SR",
#     )
#     for i in range(3):
#         ax[i].axvspan(
#             X_test_time[leak_start_idx],
#             X_test_time[leak_end_idx],
#             color="green",
#             label="Leak start-end",
#             alpha=0.1,
#         )
#         ax[i].legend()

# %% Format data batch
# one batch == one node time series.
# This approach is used for GPU acceleration


def calculate_lag_features_batch(X, lags):
    batch_size = X.shape[0]
    n = X.shape[1]
    features = torch.empty(size=(batch_size, n - lags, lags))
    targets = torch.empty(
        size=(
            batch_size,
            n - lags,
        )
    )
    for bi in range(batch_size):
        for ri in range(n - lags):
            features[bi, ri, :] = X[bi, ri : ri + lags]
            targets[bi, ri] = X[bi, ri + lags]

    return features, targets


def scale_batch(data, mean, std, nan_replacement=1e-6):
    assert data.size(0) == mean.size(0) and data.size(0) == std.size(0)
    scaled_data = (data - mean) / std
    scaled_data[torch.isnan(scaled_data)] = nan_replacement
    return scaled_data


def fit_transform_PCA_batch(scaled_data, n_components=5):
    pcas = []
    transformed_data = torch.empty(
        size=(scaled_data.size(0), scaled_data.size(1), n_components)
    )
    for i in range(scaled_data.size(0)):
        pca = PCA(n_components=n_components)
        transformed_data[i] = torch.tensor(
            pca.fit_transform(scaled_data[i]), dtype=torch.float32
        )
        pcas.append(pca)

    return transformed_data, pcas


def transform_PCA_batch(scaled_data, pcas):
    transformed_data = torch.empty(
        size=(scaled_data.size(0), scaled_data.size(1), pcas[0].n_components)
    )

    for i in range(scaled_data.size(0)):
        transformed_data[i] = torch.tensor(
            pcas[i].transform(scaled_data[i]), dtype=torch.float32
        )

    return transformed_data


if True:
    lags = 150
    components = 10
    X_train, y_train = calculate_lag_features_batch(noleak_data_train, lags)
    train_mean = torch.mean(X_train, dim=(1, 2), keepdim=True)
    train_std = torch.std(X_train, dim=(1, 2), keepdim=True)
    X_train, y_train = scale_batch(
        X_train, train_mean, train_std
    ), scale_batch(y_train, train_mean.squeeze(-1), train_std.squeeze(-1))

    X_train, pcas = fit_transform_PCA_batch(X_train, n_components=components)

    X_test, y_test = calculate_lag_features_batch(noleak_data_test, lags)
    X_test, y_test = scale_batch(X_test, train_mean, train_std), scale_batch(
        y_test, train_mean.squeeze(-1), train_std.squeeze(-1)
    )
    X_test = transform_PCA_batch(X_test, pcas)

    print(f"X_train: {X_train.dtype}")
    print(f"y_train: {y_train.dtype}")
    print(f"X_test: {X_test.dtype}")
    print(f"y_test: {y_test.dtype}")

    print(f"X_train hasnan: {bool(torch.sum(torch.isnan(X_train)))}")
    print(f"y_train hasnan: {bool(torch.sum(torch.isnan(y_train)))}")
    print(f"X_test hasnan: {bool(torch.sum(torch.isnan(X_test)))}")
    print(f"y_test hasnan: {bool(torch.sum(torch.isnan(y_test)))}")

    print(
        "Allocated memory X_train: %.3f MB"
        % ((X_train.nelement() * X_train.element_size()) / (1024 * 1024))
    )
    print(
        "Allocated memory y_train: %.3f MB"
        % ((y_train.nelement() * y_train.element_size()) / (1024 * 1024))
    )

    print(
        "Allocated memory X_test: %.3f MB"
        % ((X_test.nelement() * X_test.element_size()) / (1024 * 1024))
    )

    print(
        "Allocated memory y_test: %.3f MB"
        % ((y_test.nelement() * y_test.element_size()) / (1024 * 1024))
    )

# %% Train one model per node


def train_one_model(X_train, y_train, train_iter, lr, print_rate=1):
    noise_constraint = gpytorch.constraints.GreaterThan(1e-6)

    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=noise_constraint
    )
    model = ExactGPModel(X_train, y_train, likelihood)

    likelihood.train()
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    for i in range(train_iter):
        optimizer.zero_grad()
        output = model(X_train)
        loss = -mll(output, y_train)
        loss.backward()
        if i % print_rate == 0:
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

    return model, likelihood


def predict_one_node(model, likelihood, x_test_data):
    model.eval()
    likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        pred = likelihood(model(x_test_data))
        return pred


def evaluate_one_model(y_test_data, preds, preds_lopf, title):
    lower, upper = preds.confidence_region()
    MSE = mean_squared_error(y_test_data.numpy(), preds.mean.numpy())
    MAE = mean_absolute_error(y_test_data.numpy(), preds.mean.numpy())
    MSE_LOFP = mean_squared_error(y_test_data.numpy(), preds_lopf.numpy())
    MAE_LOFP = mean_absolute_error(y_test_data.numpy(), preds_lopf.numpy())
    coverage_error = gpytorch.metrics.quantile_coverage_error(
        preds, y_test_data, quantile=95.0
    )
    NLPD = gpytorch.metrics.negative_log_predictive_density(preds, y_test_data)

    print(f"MSE (GPR|LOPF): {MSE:.4F} | {MSE_LOFP:.4F}")
    print(f"MAE (GPR|LOPF): {MAE:.4F} | {MAE_LOFP:.4F}")
    print(f"Quant. Coverage Error: {coverage_error}")
    print(f"Quant. Coverage Error: {coverage_error:.3f}")
    print(f"NLPD: {NLPD.item():.3f}")
    return MSE, MAE, MSE_LOFP, MAE_LOFP, coverage_error, NLPD


def plot_one_model(
    X_test_time, y_test, preds_mean, lopf_preds, lower, upper, title
):
    f, ax = plt.subplots(1, 1, figsize=(10, 8))
    ax.set_title(title)
    ax.plot(
        X_test_time,
        y_test.numpy(),
        "b",
        label="Ground truth",
    )
    ax.plot(
        X_test_time,
        preds_mean.numpy(),
        "r",
        label="Predictive mean",
    )
    ax.plot(
        X_test_time,
        lopf_preds.numpy(),
        "orange",
        label="LOFP",
    )
    ax.fill_between(
        X_test_time,
        lower.numpy(),
        upper.numpy(),
        alpha=0.5,
    )
    ax.set_ylim()
    ax.legend()


if True:
    overall_metrics = {
        "MSE": [],
        "MAE": [],
        "MSE (LOFP)": [],
        "MAE (LOFP)": [],
        "QCE": [],
        "NLPD": [],
    }
    training_iterations = 1
    models = {}
    for node_id in node_name_list:
        print(f"\nTraining on node {node_id} data")
        node_idx = node_name_list.index(node_id)
        node_model, node_likelihood = train_one_model(
            X_train[node_idx, :],
            y_train[node_idx, :],
            train_iter=training_iterations,
            lr=0.1,
            print_rate=10,
        )
        models[node_id] = (node_model, node_likelihood)
        preds = predict_one_node(
            node_model, node_likelihood, X_test[node_idx, :]
        )

        y_test_real = inverse_scale(
            y_test[node_idx, :], train_mean[node_idx], train_std[node_idx]
        )
        preds_mean_real = inverse_scale(
            preds.mean, train_mean[node_idx], train_std[node_idx]
        )
        lower, upper = preds.confidence_region()
        lower_real = inverse_scale(
            lower, train_mean[node_idx], train_std[node_idx]
        )
        upper_real = inverse_scale(
            upper, train_mean[node_idx], train_std[node_idx]
        )
        lopf_preds_real = inverse_scale(
            torch.cat((y_train[node_idx, -1:], y_test[node_idx, :-1])),
            train_mean[node_idx],
            train_std[node_idx],
        )
        MSE, MAE, MSE_LOFP, MAE_LOFP, QCE, NLPD = evaluate_one_model(
            y_test[node_idx, :],
            preds,
            torch.cat((y_train[node_idx, -1:], y_test[node_idx, :-1])),
            title=f"Evaluating model: {node_id}",
        )
        overall_metrics["MSE"].append(MSE)
        overall_metrics["MAE"].append(MAE)
        overall_metrics["MSE (LOFP)"].append(MSE_LOFP)
        overall_metrics["MAE (LOFP)"].append(MAE_LOFP)
        overall_metrics["QCE"].append(QCE)
        overall_metrics["NLPD"].append(NLPD)

        X_test_time = time[lags + noleak_data_train_idx : noleak_data_end_idx]

        if False:
            plot_one_model(
                X_test_time,
                y_test_real.squeeze(),
                preds_mean_real.squeeze(),
                lopf_preds_real.squeeze(),
                lower_real.squeeze(),
                upper_real.squeeze(),
                f"Node: {node_id}",
            )

    print("\n===== OVERALL METRICS ====")
    for k, v in overall_metrics.items():
        print(f"{k}: {np.mean(v):.3f}")

# %% Uncertainty Estimation


class EarlyStopper:
    def __init__(self, patience=1, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = float("inf")

    def early_stop(self, validation_loss):
        if validation_loss < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.counter = 0
        elif validation_loss > (self.min_validation_loss + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False


def train_one_model(
    X_train, y_train, X_val, y_val, train_iter, lr, print_rate=1
):
    noise_constraint = gpytorch.constraints.GreaterThan(1e-6)

    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=noise_constraint
    )
    model = ExactGPModel(X_train, y_train, likelihood)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    early_stopper = EarlyStopper(patience=3, min_delta=0.1)

    losses = {"train_loss": [], "val_loss": []}
    for i in range(train_iter):
        likelihood.train()
        model.train()
        optimizer.zero_grad()
        output = model(X_train)
        loss = -mll(output, y_train)
        loss.backward()
        val_loss = validate_one_model(model, likelihood, X_val, y_val)
        losses["train_loss"].append(loss.item())
        losses["val_loss"].append(val_loss.item())
        if early_stopper.early_stop(val_loss):
            break

        if i % print_rate == 0:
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

    return losses, model, likelihood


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


lags = 20
components = 10

X_train, y_train = calculate_lag_features_batch(noleak_data_train, lags)
train_mean = torch.mean(X_train, dim=(1, 2), keepdim=True)
train_std = torch.std(X_train, dim=(1, 2), keepdim=True)
X_train, y_train = scale_batch(X_train, train_mean, train_std), scale_batch(
    y_train, train_mean.squeeze(-1), train_std.squeeze(-1)
)

X_train, pcas = fit_transform_PCA_batch(X_train, n_components=components)


X_val, y_val = calculate_lag_features_batch(noleak_data_test, lags)
X_val, y_val = scale_batch(X_val, train_mean, train_std), scale_batch(
    y_val, train_mean.squeeze(-1), train_std.squeeze(-1)
)
X_val = transform_PCA_batch(X_val, pcas)

X_test, y_test = calculate_lag_features_batch(leak_data, lags)
X_test, y_test = scale_batch(X_test, train_mean, train_std), scale_batch(
    y_test, train_mean.squeeze(-1), train_std.squeeze(-1)
)
X_test = transform_PCA_batch(X_test, pcas)

X_test_time = time[lags + noleak_data_end_idx :]
uncertainty_band = torch.empty(size=(y_test.shape[0], y_test.shape[1]))
training_iterations = 5
for node_id in node_name_list:
    print(f"Training on node {node_id} data")
    node_idx = node_name_list.index(node_id)
    _, node_model, node_likelihood = train_one_model(
        X_train[node_idx, :],
        y_train[node_idx, :],
        X_val[node_idx, :],
        y_val[node_idx, :],
        train_iter=training_iterations,
        lr=0.1,
        print_rate=10,
    )
    # node_model, node_likelihood = models[node_id]
    preds = predict_one_node(node_model, node_likelihood, X_test[node_idx, :])

    log_prob = torch.tensor(
        [preds.log_prob(y_test[node_idx, i]) for i in range(y_test.size(1))]
    )
    neg_log_prob = -log_prob
    std_res = zscore(y_test[node_idx, :].squeeze(), preds.mean, preds.variance)

    y_test_real = inverse_scale(
        y_test[node_idx, :], train_mean[node_idx], train_std[node_idx]
    )
    preds_mean_real = inverse_scale(
        preds.mean, train_mean[node_idx], train_std[node_idx]
    )
    lower, upper = preds.confidence_region()
    lower_real = inverse_scale(
        lower, train_mean[node_idx], train_std[node_idx]
    )
    upper_real = inverse_scale(
        upper, train_mean[node_idx], train_std[node_idx]
    )

    hi = inverse_scale(
        preds.mean + std_res * preds.stddev,
        train_mean[node_idx],
        train_std[node_idx],
    )
    lo = inverse_scale(
        preds.mean - std_res * preds.stddev,
        train_mean[node_idx],
        train_std[node_idx],
    )
    evaluate_one_model(
        y_test[node_idx, :],
        preds,
        torch.cat((y_train[node_idx, -1:], y_test[node_idx, :-1])),
        None,
    )
    uncertainty_band[node_idx, :] = preds.stddev

    if False:
        f, ax = plt.subplots(3, 1, figsize=(10, 8))
        ax[0].set_title(f"Node: {node_id}")
        leak_start_idx = np.argmin(
            np.abs(X_test_time - leak_start_time / one_hour_s / 24)
        )
        leak_end_idx = np.argmin(
            np.abs(X_test_time - leak_end_time / one_hour_s / 24)
        )

        ax[0].plot(
            X_test_time,
            preds_mean_real.squeeze().numpy(),
            "r",
            label="Predictive mean",
        )
        ax[0].plot(
            X_test_time,
            y_test_real.squeeze().numpy(),
            "b",
            label="Ground Truth",
        )
        ax[0].fill_between(
            X_test_time,
            lo.squeeze().numpy(),
            hi.squeeze().numpy(),
            alpha=0.5,
            label="Uncertainty",
        )
        ax[1].plot(
            X_test_time,
            neg_log_prob.numpy(),
            "k",
            alpha=0.5,
            label="NLPD",
        )
        ax[2].plot(
            X_test_time,
            std_res.numpy(),
            "k",
            alpha=0.5,
            label="SR",
        )
        for i in range(3):
            ax[i].axvspan(
                X_test_time[leak_start_idx],
                X_test_time[leak_end_idx],
                color="green",
                label="Leak start-end",
                alpha=0.1,
            )
            ax[i].legend()


# %% Visualize uncertainties
def visualize_uncertainties(
    acc_matrix,  # num rows = num sims, num cols = num nodes
    x_ticks,
    y_ticks,
    leak_idx,
    title,
    row_spacing=5,
    col_spacing=1,
):
    accuracies = []
    for sim_idx in range(acc_matrix.shape[0]):
        simulation_values = []
        for node_idx in range(acc_matrix.shape[1]):
            simulation_values.append(
                np.full(
                    shape=(row_spacing, col_spacing),
                    fill_value=acc_matrix[sim_idx, node_idx],
                )
            )
        all_node_acc = np.concatenate(simulation_values, axis=1)
        accuracies.append(all_node_acc)

    accuracies = np.concatenate(accuracies, axis=0)

    fig, axs = plt.subplots(1, 1)
    fig.suptitle(title)
    im = axs.imshow(accuracies)

    # cbar = plt.colorbar(accuracies)
    # cbar.ax.set_title('Your Label',fontsize=8)

    # axs.set_xticklabels(x_ticks)
    axs.set_xlabel("Time idx")
    if y_ticks is not None:
        axs.set_yticks(
            [
                i
                for i in range(
                    int(row_spacing // 2), accuracies.shape[0], row_spacing
                )
            ]
        )

        axs.set_yticklabels(y_ticks)

    line_pos = leak_idx * col_spacing + col_spacing / 2
    axs.axvline(x=line_pos, color="r", linestyle="--")
    # axs.set_ylabel("Simulations")
    cbar = plt.colorbar(im, label="Uncertainty band width")


leak_start_idx = np.argmin(
    np.abs(X_test_time - leak_start_time / one_hour_s / 24)
)
leak_end_idx = np.argmin(np.abs(X_test_time - leak_end_time / one_hour_s / 24))
visualize_uncertainties(
    acc_matrix=uncertainty_band,
    x_ticks=X_test_time,
    y_ticks=[f"Node {node_name}" for node_name in node_name_list],
    leak_idx=leak_start_idx,
    title="Uncertainty over nodes",
    row_spacing=10,
    col_spacing=1,
)
