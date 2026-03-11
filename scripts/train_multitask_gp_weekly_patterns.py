# -*- coding: utf-8 -*-
"""
Multitask Gaussian Process on Weekly Data Patterns.

This script implements multitask GP models specifically designed for weekly
data patterns in water distribution networks. Features include:
- Weekly periodicity modeling with custom periodic kernels
- Multi-node simultaneous forecasting
- Seasonal pattern capture
- Uncertainty visualization across nodes

Created on Mon Nov 24 12:29:51 2025
@author: gabri
"""
import os
import sys
import torch
import gpytorch

import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from tqdm import tqdm
from scipy.stats import norm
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
from dataset_generation.simulation_generation import (
    generate_single_wntr_Net1_simulation,
)

# %% Constants

one_minute_s = 60
one_hour_s = 60 * one_minute_s
one_day_s = 24 * one_hour_s
one_week_s = 7 * one_day_s

sampling_rate = 4  # Hourly
timestep_s = 15 * one_minute_s
pattern_timestep_s = one_hour_s

sim_duration_s = 5 * one_week_s

leak_start_time = 4 * one_week_s + 3 * one_day_s
leak_end_time = sim_duration_s

week_time_idx = torch.arange(0, one_week_s / timestep_s, dtype=torch.int32)
num_samples_week = len(week_time_idx)
week_time_ds_idx = torch.tensor(
    [i for i in week_time_idx if i % sampling_rate == 0], dtype=torch.int32
)

leak_start_time_idx = int(3 * one_day_s / timestep_s)
leak_end_time_idx = int(one_week_s / timestep_s) - 1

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

pattern = default_Net1_daily_pattern
season_multiplier = 1
node_name_list = [
    # "10",
    "11",
    # "12",
    "13",
    # "21",
    # "22",
    "23",
    "31",
    "32",
    # "2",
    # "9",
]

leak_area = 0.0005
leak_node = "22"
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

train_y = torch.stack(
    [
        torch.sin(week_time_idx * (2 * 3.14))
        + torch.randn(week_time_idx.size()) * 0.2,
        torch.cos(week_time_idx * (2 * 3.14))
        + torch.randn(week_time_idx.size()) * 0.2,
    ],
    -1,
)
pressure_time_series = torch.empty(
    size=(
        int((sim_duration_s + timestep_s) / timestep_s),
        len(node_name_list),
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
    morning_multiplier=1.0,
    afternoon_multiplier=1.0,
    evening_multiplier=1.0,
    night_multiplier=1.0,
    weekend_multiplier=1.0,
    tank_controls=control_lvl,
    leak_node=leak_node,
    leak_area=leak_area,
    leak_start_time_seconds=leak_start_time,
    leak_end_time_seconds=leak_end_time,
    noise_std=noise_level,
)

if not season_result:
    print("Failed to run {season_name} - {control_lvl} control")

NODE_NAME_MAPPINGS = {}
for node_idx, node_id in enumerate(node_name_list):
    NODE_NAME_MAPPINGS[node_id] = node_idx
    pressure_time_series[:, node_idx] = torch.tensor(
        season_result.node[quantity][node_id].values, dtype=torch.float32
    )

# %% Split dataset in no leak / leak datasets
# Train/Test NOLEAK


data_splits = {"train": None, "validation": None, "test": None, "leak": None}

for i, k in enumerate(data_splits.keys()):
    updated_idxs = (i + 1) * num_samples_week + week_time_idx
    s = slice(updated_idxs[0], updated_idxs[-1] + 1)
    data_splits[k] = pressure_time_series[s, :]

if False:
    node_name = "22"
    node_idx = NODE_NAME_MAPPINGS[node_name]
    plt.figure()
    plt.title(f"Train|Test split for Node: '{node_name}'")
    plt.plot(
        week_time_idx,
        data_splits["train"][:, node_idx],
        color="blue",
        label="Train no leak data",
    )
    plt.plot(
        num_samples_week + week_time_idx,
        data_splits["validation"][:, node_idx],
        color="orange",
        label="Validation no leak data",
    )
    plt.plot(
        2 * num_samples_week + week_time_idx,
        data_splits["test"][:, node_idx],
        color="red",
        label="Test no leak data",
    )
    plt.plot(
        3 * num_samples_week + week_time_idx,
        data_splits["leak"][:, node_idx],
        color="purple",
        label="Test leak data",
    )
    plt.vlines(
        [
            (3 * num_samples_week + week_time_idx)[leak_start_time_idx],
            (3 * num_samples_week + week_time_idx)[leak_end_time_idx],
        ],
        torch.min(pressure_time_series[:, node_idx]),
        torch.max(pressure_time_series[:, node_idx]),
        color="black",
        linestyles="--",
        label="Leak start-end",
    )
    plt.xlabel("Time[d]")
    plt.ylabel("Cluster summed pressure")
    plt.legend()
    plt.show()


# %% Train model
class ExactMultiGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(ExactMultiGPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.MultitaskMean(
            gpytorch.means.ZeroMean(), num_tasks=len(NODE_NAME_MAPPINGS.keys())
        )
        self.lconst = gpytorch.constraints.Interval(0.1, 3)
        self.pconst = gpytorch.constraints.Interval(50, 70)
        self.svarconst = gpytorch.constraints.Interval(-5, 5)
        self.covar_module = gpytorch.kernels.MultitaskKernel(
            ProductKernel(
                ScaleKernel(
                    PeriodicKernel(period_length_constraint=self.pconst),
                    outputscale_constraint=self.svarconst,
                ),
                RQKernel(lengthscale_constraint=self.lconst),
            ),
            num_tasks=len(NODE_NAME_MAPPINGS.keys()),
            rank=1,
        )

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultitaskMultivariateNormal(
            mean_x, covar_x
        )


def calculate_binned_calibration_error(
    y_true,
    mu_pred,
    sigma_pred,
    n_bins=10,
    confidence_levels=[0.75, 0.95, 0.97],
):
    sorted_indices = np.argsort(sigma_pred.detach().numpy())
    n_points = len(y_true)

    mean_calibration_errors = {}
    detailed_results = {}

    for conf_level in confidence_levels:
        predicted_coverage = conf_level
        z_score = norm.ppf((1 + predicted_coverage) / 2)

        bin_errors = []
        bin_details = []

        for i in range(n_bins):
            start_idx = i * (n_points // n_bins)
            end_idx = (i + 1) * (n_points // n_bins)

            if i == n_bins - 1:
                end_idx = n_points

            bin_indices = sorted_indices[start_idx:end_idx]

            y_bin = y_true[bin_indices]
            mu_bin = mu_pred[bin_indices]
            sigma_bin = sigma_pred[bin_indices]

            lower_bound = mu_bin - z_score * sigma_bin
            upper_bound = mu_bin + z_score * sigma_bin

            is_inside = (y_bin >= lower_bound) & (y_bin <= upper_bound)

            empirical_coverage = torch.mean(is_inside, dtype=torch.float32)

            error = torch.abs(empirical_coverage - predicted_coverage)
            bin_errors.append(error)

            bin_details.append(
                {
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

        mean_calibration_errors[conf_level] = np.mean(bin_errors)
        detailed_results[conf_level] = bin_details

    return mean_calibration_errors, detailed_results


def train(
    X_train,
    y_train,
    train_iter,
    lr,
    noise_prior,
    noise_constraint,
    print_rate=1,
):
    likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(
        num_tasks=len(NODE_NAME_MAPPINGS.keys()),
        noise_prior=noise_prior,
        noise_constraint=noise_constraint,
    )
    model = ExactMultiGPModel(X_train, y_train, likelihood)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    train_loss = []

    for i in tqdm(range(train_iter), desc="Training model"):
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


def tsr2dct(tensor, node_mapping):
    if tensor.ndim == 2:
        return {
            node_id: tensor[:, node_idx]
            for node_id, node_idx in node_mapping.items()
        }
    else:
        return {
            node_id: tensor[node_idx].item()
            for node_id, node_idx in node_mapping.items()
        }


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

        calib_results = {}
        for node_id, node_idx in NODE_NAME_MAPPINGS.items():
            (
                mean_calibration_errors,
                detailed_results,
            ) = calculate_binned_calibration_error(
                y_val[:, node_idx],
                output.mean[:, node_idx],
                output.stddev[:, node_idx],
                n_bins=5,
            )
            calib_results[node_id] = detailed_results

        standardized_residuals = tsr2dct(
            (y_val - output.mean) / output.stddev,
            NODE_NAME_MAPPINGS,
        )
        nlpd = gpytorch.metrics.negative_log_predictive_density(output, y_val)
        mse = tsr2dct(
            gpytorch.metrics.mean_squared_error(output, y_val),
            NODE_NAME_MAPPINGS,
        )
        rmse = tsr2dct(
            torch.sqrt(gpytorch.metrics.mean_squared_error(output, y_val)),
            NODE_NAME_MAPPINGS,
        )
        calib_errors = {
            perc: tsr2dct(
                gpytorch.metrics.quantile_coverage_error(
                    output, y_val, quantile=perc
                ),
                NODE_NAME_MAPPINGS,
            )
            for perc in [75, 95, 97]
        }
        return {
            "MLL": loss.item(),
            "NLPD": nlpd.item(),
            "MSE": mse,
            "RMSE": rmse,
            # "Mean calibration errors": mean_calibration_errors,
            "Quant. cov. errors": calib_errors,
            "Calibration error results": calib_results,
            "Standardized residuals": standardized_residuals,
        }


if True:
    train_mean = torch.mean(data_splits["train"][week_time_ds_idx, :], dim=0)

    X_train = week_time_ds_idx
    y_train = data_splits["train"][week_time_ds_idx, :] - train_mean

    X_val = week_time_idx
    y_val = data_splits["validation"] - train_mean

    X_test = week_time_idx
    y_test = data_splits["test"] - train_mean

    noise_prior = gpytorch.priors.NormalPrior(loc=noise_level, scale=0.01)
    noise_constraint = gpytorch.constraints.GreaterThan(1e-3)

    (
        train_loss,
        trained_model,
        likelihood,
    ) = train(
        X_train,
        y_train,
        train_iter=10,
        lr=0.1,
        noise_prior=noise_prior,
        noise_constraint=noise_constraint,
        print_rate=None,
    )

    val_results = validate(
        trained_model,
        likelihood,
        X_val,
        y_val,
    )
    test_results = validate(
        trained_model,
        likelihood,
        X_test,
        y_test,
    )

    # for param, value in trained_model.state_dict().items():
    #     print(f"{param}   {value}")

    # for i, node_id in enumerate(["22", "32"]):
    #     plt.figure()
    #     output = trained_model(X_val)
    #     low, high = output.confidence_region()
    #     node_idx = NODE_NAME_MAPPINGS[node_id]
    #     plt.plot(
    #         X_val,
    #         y_val[:, node_idx],
    #         color="orange",
    #         label="Validation data" if i == 0 else "",
    #     )

    #     plt.plot(
    #         X_val.detach().numpy(),
    #         output.mean.detach().numpy()[:, node_idx],
    #         label=node_id,
    #     )
    #     plt.fill_between(
    #         X_val.detach().numpy(),
    #         low.detach().squeeze().numpy()[:, node_idx],
    #         high.detach().squeeze().numpy()[:, node_idx],
    #         alpha=0.5,
    #         color="grey",
    #     )
    #     plt.legend()
    #     plt.show()


# %% Visualize uncertainties
def zscore(x, mean, variance):
    return torch.abs(x - mean) / variance


X_test = week_time_idx
y_test = data_splits["leak"] - train_mean
preds = trained_model(X_test)

std_res = zscore(y_test, preds.mean, preds.variance)
lower, upper = preds.confidence_region()

hi = (preds.mean + std_res * preds.stddev).T
lo = (preds.mean - std_res * preds.stddev).T
uncertainty_band = torch.empty(size=(y_test.shape[1], y_test.shape[0]))
for node_id, node_idx in NODE_NAME_MAPPINGS.items():
    uncertainty_band[node_idx, :] = torch.abs(
        hi[node_idx, :] - lo[node_idx, :]
    )


def visualize_uncertainties(
    acc_matrix,  # num rows = num sims, num cols = num nodes
    # x_ticks,
    y_ticks,
    leak_idx,
    title,
    row_spacing=5,
    col_spacing=1,
):
    accuracies = []
    for sim_idx in range(acc_matrix.size()[0]):
        simulation_values = []
        for node_idx in range(acc_matrix.size()[1]):
            simulation_values.append(
                torch.full(
                    size=(row_spacing, col_spacing),
                    fill_value=acc_matrix[sim_idx, node_idx].item(),
                )
            )
        all_node_acc = torch.concatenate(simulation_values, axis=1)
        accuracies.append(all_node_acc)

    accuracies = torch.concatenate(accuracies, axis=0)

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
                    int(row_spacing // 2), accuracies.size()[0], row_spacing
                )
            ]
        )

        axs.set_yticklabels(y_ticks)

    line_pos = leak_idx * col_spacing + col_spacing / 2
    axs.axvline(x=line_pos, color="r", linestyle="--")
    # axs.set_ylabel("Simulations")
    cbar = plt.colorbar(im, label="Uncertainty band width")


# leak_start_idx = np.argmin(
#     np.abs(X_test_time - leak_start_time / one_hour_s / 24)
# )
# leak_end_idx = np.argmin(np.abs(X_test_time - leak_end_time / one_hour_s / 24))
visualize_uncertainties(
    acc_matrix=uncertainty_band,
    # x_ticks=X_test_time,
    y_ticks=[f"Node {node_name}" for node_name in node_name_list],
    leak_idx=leak_start_time_idx,
    title="Uncertainty over nodes",
    row_spacing=10,
    col_spacing=1,
)
