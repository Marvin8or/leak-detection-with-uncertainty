# -*- coding: utf-8 -*-
"""
Network-Wide Aggregated GPR with Node Decomposition.

This script trains GP models on aggregated network-wide pressure data and
decomposes predictions to individual nodes using learned proportions.
Features include:
- Network-wide aggregated GP forecasting
- Node proportion calculation from historical data
- Decomposed predictions for individual nodes
- Uncertainty quantification on leak data

Created on Wed Oct 15 10:48:36 2025
@author: gabri
"""
# %% Imports
import os
import sys
import numpy as np
import seaborn as sns
import matplotlib as mpl
import matplotlib.pyplot as plt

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
one_hour_s = 4 * timestep_s
one_day_s = 24 * one_hour_s
one_week_s = 7 * one_day_s
one_month_s = 30 * one_day_s
pattern_timestep_s = one_hour_s

sim_duration_s = one_month_s + 3 * one_day_s
noleak_period = one_month_s
analyisis_period = one_week_s

leak_start_time = one_month_s + 1 * one_day_s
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

# %% Reserve data for similarity analysis
analyisis_period_data = simulation_time_series[:, :analyisis_period_idx]


def minmax(data):
    _min = np.min(data)
    _max = np.max(data)
    return (data - _min) / (_max - _min)


def scale_data(data, new_min, new_max):
    old_min = np.min(data)
    old_max = np.max(data)
    if old_min == old_max:
        return np.full_like(data, new_min)

    scaled_data = (data - old_min) / (old_max - old_min) * (
        new_max - new_min
    ) + new_min
    return scaled_data


def euclidian_similarity(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum((x1 - x2) ** 2))


def calculate_similarity(data: np.ndarray, algorithm) -> np.ndarray:
    assert len(data.shape) == 2  # Make sure its a 2D matrix
    num_series = data.shape[0]
    result = np.empty(shape=(num_series, num_series))  # NxN

    for ni in range(num_series):
        for nj in range(num_series):
            result[ni, nj] = algorithm(data[ni], data[nj])

    # mask = ~np.eye(result.shape[0], dtype=bool)
    # off_diagonal_values = result[mask]
    # result[mask] = -2 * minmax(off_diagonal_values) + 1
    # result = minmax(result)
    return result


def visualize_matrix(
    matrix,
    x_ticks,
    y_ticks,
    title,
    cmap,
    colorbar_label,
    row_spacing=5,
    col_spacing=5,
):
    reshaped_matrix = []
    for ri in range(matrix.shape[0]):
        row_values = []
        for ci in range(matrix.shape[1]):
            row_values.append(
                np.full(
                    shape=(row_spacing, col_spacing),
                    fill_value=matrix[ri, ci],
                )
            )
        row_values = np.concatenate(row_values, axis=1)
        reshaped_matrix.append(row_values)

    reshaped_matrix = np.concatenate(reshaped_matrix, axis=0)

    fig, axs = plt.subplots(1, 1)
    fig.suptitle(title)
    im = axs.imshow(reshaped_matrix, cmap=cmap)

    # axs.set_xticklabels(x_ticks)
    axs.xaxis.tick_top()
    if x_ticks is not None:
        axs.set_xticks(
            [
                i
                for i in range(
                    int(col_spacing // 2),
                    reshaped_matrix.shape[1],
                    col_spacing,
                )
            ]
        )

        axs.set_xticklabels(x_ticks, rotation=90)
    if y_ticks is not None:
        axs.set_yticks(
            [
                i
                for i in range(
                    int(row_spacing // 2),
                    reshaped_matrix.shape[0],
                    row_spacing,
                )
            ]
        )

        axs.set_yticklabels(y_ticks)
    cbar = plt.colorbar(im, label=colorbar_label)


def visualize_clusters(similarity_matrix, node_names, title):
    """
    Visualizes a similarity matrix as a clustered heatmap with dendrograms.

    Args:
        similarity_matrix (np.ndarray): The matrix of similarity scores.
        node_names (list): The names of the nodes, for labels.
        title (str): The title for the plot.
    """

    # The clustermap function performs hierarchical clustering to reorder the matrix
    # and displays it with dendrograms.
    # Note: Hierarchical clustering typically works with *dissimilarity* (distance).
    # If your matrix represents similarity (higher is better), you may need to convert it.
    # For Euclidean distance, which is a dissimilarity measure, this is not necessary.

    g = sns.clustermap(
        similarity_matrix,
        cmap="viridis",  # You can choose any colormap
        xticklabels=node_names,
        yticklabels=node_names,
        cbar_kws={"label": "Euclidean Distance"},
    )

    # Adjust plot aesthetics
    g.fig.suptitle(title, y=1.02)  # Add a title
    plt.setp(g.ax_heatmap.get_xticklabels(), rotation=90)
    plt.setp(g.ax_heatmap.get_yticklabels(), rotation=0)


eucl_similarity_matrix = calculate_similarity(
    analyisis_period_data, euclidian_similarity
)
if False:
    visualize_clusters(
        eucl_similarity_matrix,
        [f"Node {nname}" for nname in node_name_list],
        "Hierarchical Clustering of Node Demand Time Series",
    )
    visualize_matrix(
        eucl_similarity_matrix,
        x_ticks=[f"Node {nname}" for nname in node_name_list],
        y_ticks=[f"Node {nname}" for nname in node_name_list],
        # cmap=mpl.colormaps["seismic"],
        cmap=None,
        title=None,
        colorbar_label="Euclidean similarity",
    )

if False:
    groups = ["32", "10", "31", "2", "9", ["23", "11", "21", "12", "13", "22"]]

    plt.figure()
    plt.title("Grouped nodes")
    for i, grp in enumerate(groups):
        if isinstance(grp, list):
            for gi in grp:
                plt.plot(
                    time,
                    simulation_time_series[node_name_list.index(gi), :],
                    label=f"group {i}" if gi == 0 else "",
                    color="green",
                )
        else:
            plt.plot(
                time,
                simulation_time_series[node_name_list.index(grp), :],
                label=f"group {i}",
            )
    plt.legend()
    plt.xlabel("Time [d]")
    plt.ylabel("Pressure [psi]")
    plt.grid()
    plt.show()

# %% Aggregate clusters
network_clusters = {
    "32": "32",
    "10": "10",
    "31": "31",
    "2": "2",
    "9": "9",
    "cluster_1": ["23", "11", "21", "12", "13", "22"],
}


def aggregate(data, node_name_list, clusters):
    result = np.empty(shape=(len(clusters.keys()), data.shape[1]))

    for i, group in enumerate(clusters.keys()):
        if isinstance(clusters[group], list):
            mask = np.array(
                [node_name_list.index(name) for name in clusters[group]]
            )
        else:
            mask = np.array([node_name_list.index(clusters[group])])
        result[i] = np.sum(data[mask, :], axis=0)

    return result


def calculate_proportions(data, cluster_agg_data, cluster_name_list):
    result = {}
    T = data.shape[1]
    for cl_name in cluster_name_list:
        result[cl_name] = (
            1
            / T
            * np.sum(data[cluster_name_list.index(cl_name)] / cluster_agg_data)
        )

    return result


clustered_data = aggregate(
    simulation_time_series,
    node_name_list,
    network_clusters,
)
aggregated_data = np.sum(simulation_time_series, axis=0)

network_proportions = calculate_proportions(
    clustered_data,
    aggregated_data,
    list(network_clusters.keys()),
)


if True:
    plt.figure()
    plt.title("Aggregated time series of entire WDN")
    plt.plot(aggregated_data)
    # plt.legend()
    plt.grid()
    plt.show()

# %% Split dataset in no leak / leak datasets
# Train/Test NOLEAK

# Get critical timestamps in downsampled data
noleak_data_train = aggregated_data[:noleak_data_train_idx]
noleak_data_test = aggregated_data[noleak_data_train_idx:noleak_data_end_idx]

noleak_data = aggregated_data[:noleak_data_end_idx]
leak_data = aggregated_data[noleak_data_end_idx:]


if True:
    idx = list(network_clusters.keys()).index("cluster_1")
    plt.figure()
    plt.title("Train|Test split for 'cluster_1'")
    plt.plot(
        time[:noleak_data_train_idx],
        noleak_data_train,
        color="green",
        label="Train no leak data",
    )
    plt.plot(
        time[noleak_data_train_idx:noleak_data_end_idx],
        noleak_data_test,
        color="blue",
        label="Test no leak data",
    )
    plt.plot(
        time[noleak_data_end_idx:],
        leak_data,
        color="red",
        label="Test leak data",
    )
    plt.vlines(
        [time[leak_start_time_idx], time[leak_end_time_idx]],
        np.min(aggregated_data),
        np.max(aggregated_data),
        color="black",
        linestyles="--",
        label="Leak start-end",
    )
    plt.xlabel("Time[d]")
    plt.ylabel("Cluster summed pressure")
    plt.legend()
    plt.show()

# %% Train cluster GPR model and evaluate on no leak data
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
    y_true = np.asarray(y_true).ravel()
    y_pred_mean = np.asarray(y_pred_mean).ravel()
    y_pred_std = np.asarray(y_pred_std).ravel()
    z_score = norm.ppf(0.5 + confidence_level / 2.0)
    lower_bound = y_pred_mean - z_score * y_pred_std
    upper_bound = y_pred_mean + z_score * y_pred_std
    is_within_interval = (y_true >= lower_bound) & (y_true <= upper_bound)
    coverage = np.mean(is_within_interval)
    return coverage


class LOFP:
    def __init__(self):
        self._model = lambda x: x[1:]

    def __repr__(self):
        return "Last Observation Forward Persistance (LOFP)"

    def predict(self, X):
        return self._model(X)


X_train, X_test = (
    time[:noleak_data_train_idx].reshape(-1, 1),
    time[noleak_data_train_idx:noleak_data_end_idx].reshape(-1, 1),
)

y_train, y_test = (
    noleak_data_train.reshape(-1, 1),
    noleak_data_test.reshape(-1, 1),
)


y_train_mean = np.mean(y_train)


kernel = (
    1**2
    * ExpSineSquared(
        length_scale=1, periodicity=1.0, periodicity_bounds="fixed"
    )
    + 1**2
    * ExpSineSquared(
        length_scale=5, periodicity=7.0, periodicity_bounds="fixed"
    )
    + WhiteKernel(noise_level=0.5)
)

gaussian_process = GaussianProcessRegressor(
    kernel=kernel,
    normalize_y=False,
    random_state=random_state,
)

print("Intermediate kernel on aggregated WDN data")
t_start = time_module.time()
train_mask = np.array(
    [i for i in range(X_train.shape[0]) if i % sampling_rate == 0]
)
gaussian_process.fit(
    X_train[train_mask],
    y_train[train_mask] - y_train_mean,
)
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
plt.title("Forecasting on WDN aggregated data")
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
plt.ylabel("Aggregated pressure")
plt.xlabel("Time [d]")
plt.legend()
plt.grid()
plt.show()
# %% Train on no leak data, predict uncertainty on leak data


def zscore(x, mean, variance):
    return (x - mean) / variance


cluster_idx = list(network_clusters.keys()).index("cluster_1")
X_train, X_test = (
    time[:noleak_data_end_idx].reshape(-1, 1),
    time[noleak_data_end_idx:].reshape(-1, 1),
)
y_train, y_test = (
    noleak_data.reshape(-1, 1),
    leak_data.reshape(-1, 1),
)

y_train_mean = np.mean(y_train)

gaussian_process = GaussianProcessRegressor(
    kernel=kernel, normalize_y=False, random_state=random_state
)

start = time_module.time()
train_mask = np.array(
    [i for i in range(X_train.shape[0]) if i % sampling_rate == 0]
)
gaussian_process.fit(X_train[train_mask], y_train[train_mask] - y_train_mean)
end = time_module.time()

print("Kernel:")
print(gaussian_process.kernel_)
print(f"Fitting elapsed time: {end - start}s")

mean_y_pred, std_y_pred = gaussian_process.predict(X_test, return_std=True)
mean_y_pred += y_train_mean

fig, axs = plt.subplots(1, 1)
leak_start_idx = np.argmin(np.abs(X_test - leak_start_time / 3600 / 24))
leak_end_idx = np.argmin(np.abs(X_test - leak_end_time / 3600 / 24))
axs.set_title("Network uncertainty")
axs.axvspan(
    X_test[leak_start_idx][0],
    X_test[leak_end_idx][0],
    color="green",
    label="Leak start-end",
    alpha=0.1,
)
axs.fill_between(
    X_test.ravel(),
    mean_y_pred - 1.96 * std_y_pred,
    mean_y_pred + 1.96 * std_y_pred,
    color="tab:grey",
    alpha=0.2,
    label="Confidence interval: 95%",
)
axs.fill_between(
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
axs.plot(X_test, y_test, color="blue", label="Ground truth")
axs.plot(
    X_test,
    mean_y_pred,
    color="orange",
    label="WDN GPR predicted mean",
)


axs.set_ylabel("Aggregated pressure")
axs.set_xlabel("Time [d]")
axs.legend()
axs.grid()

# Decompose network forecasts
for k, v in network_proportions.items():
    fig, axs = plt.subplots(1, 1, sharex=True)

    axs.set_title(f"Cluster {k} uncertainty")
    axs.axvspan(
        X_test[leak_start_idx][0],
        X_test[leak_end_idx][0],
        color="green",
        label="Leak start-end",
        alpha=0.1,
    )
    axs.fill_between(
        X_test.ravel(),
        (
            mean_y_pred
            - zscore(np.squeeze(y_test), mean_y_pred, np.sqrt(std_y_pred))
            * std_y_pred
        )
        * v,
        (
            mean_y_pred
            + zscore(np.squeeze(y_test), mean_y_pred, np.sqrt(std_y_pred))
            * std_y_pred
        )
        * v,
        color="tab:red",
        alpha=0.2,
        label="Cluster GPR zscore",
    )

    axs.plot(X_test, y_test * v, color="blue", label="Ground truth")
    axs.plot(
        X_test,
        mean_y_pred * v,
        color="purple",
        label="Cluster GPR predicted mean",
    )

    axs.set_ylabel("Pressure [psi]")
    axs.set_xlabel("Time [d]")
    axs.legend()
    axs.grid()
