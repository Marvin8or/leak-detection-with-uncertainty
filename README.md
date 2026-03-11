# Gaussian Process Models for Water Distribution Network Pressure Forecasting with Uncertainty Quantification

This repository contains scripts and utilities for training Gaussian Process (GP) models to forecast pressure uncertainties in Water Distribution Networks (WDN). The models provide both point predictions and uncertainty estimates, making them valuable for anomaly detection and risk assessment in water distribution systems.

## Overview

This repository focuses on probabilistic forecasting using Gaussian Process Regression (GPR) to predict pressure values and quantify prediction uncertainty. The models are trained on synthetic water distribution network data and can be used for:

### 1. Pressure Forecasting
Predict future pressure values at network nodes with quantified uncertainty.

### 2. Anomaly Detection
Identify leaks and other anomalies by detecting when observed values fall outside predicted uncertainty bounds.

![Model Uncertainty on Leak Data](images/model_uncertainty_leak.jpg)

*Model predictions and uncertainty during a leak event. The top plot shows actual pressure data (blue), model predictions (orange), and uncertainty bands (grey). The bottom plot shows the uncertainty band width over time. Notice how uncertainty significantly increases during the leak period (between the dashed vertical lines), demonstrating the model's ability to detect anomalous conditions through uncertainty quantification.*

### 3. Risk Assessment
Use uncertainty estimates for decision-making under uncertainty in water distribution operations.

### 4. Network Monitoring
Monitor multiple nodes simultaneously using multitask GP models.

## Repository Structure

```
pressure-forecasting-public-repo/
├── scripts/                    # GP training/evaluation scripts
├── dataset_generation/         # Data generation utilities
├── datasets/                    # (empty - data generated on-the-fly)
├── images/                      # Visualization images
└── README.md                    # Documentation
```

## Scripts Description

### Core Training Scripts

#### `train_multitask_gp_multinode.py`
Trains a multitask Gaussian Process model to simultaneously forecast pressure at multiple network nodes. Features:
- Multi-output GP using GPyTorch's MultitaskKernel
- Autoregressive feature engineering with lag features
- PCA-based dimensionality reduction
- Training/validation/test split on no-leak data
- Evaluation on leak scenarios for anomaly detection

#### `train_calibrate_evaluate_single_gp.py`
Complete pipeline for training, calibrating, and evaluating single-node GP models. Includes:
- Multiple kernel configurations
- Cross-validation with hyperparameter search
- Calibration metrics (coverage probability, calibration error)
- Comprehensive evaluation on test and leak data
- Binned calibration error analysis

#### `train_single_node_gp_kernel_search.py`
Comprehensive GPyTorch implementation for single-node pressure forecasting with extensive kernel experimentation:
- Autoregressive feature engineering with lag and FFT features
- Multi-level kernel search (basic and advanced combinations)
- Model calibration and uncertainty quantification
- Binned calibration error calculation
- Evaluation on both no-leak and leak scenarios

#### `train_single_node_gp_sklearn.py`
Single-node Gaussian Process Regression using scikit-learn:
- Data generation using WNTR simulations
- Feature engineering with lag features
- GPR model training with scikit-learn
- Evaluation metrics including coverage probability
- Leak detection using uncertainty quantification


### Analysis and Experimentation Scripts

#### `train_multitask_gp_weekly_patterns.py`
Multitask GP specifically designed for weekly data patterns:
- Weekly periodicity modeling with custom periodic kernels
- Multi-node simultaneous forecasting
- Seasonal pattern capture
- Uncertainty visualization across nodes

#### `train_independent_gps_per_node.py`
Multiple independent GP models for different nodes in a single simulation:
- Per-node GP training
- Custom periodic phase kernels
- Comparative analysis across nodes
- Prior sampling visualization

#### `train_aggregated_network_gp.py`
Network-wide aggregated GPR with node decomposition:
- Network-wide aggregated GP forecasting
- Node proportion calculation from historical data
- Decomposed predictions for individual nodes
- Uncertainty quantification on leak data

#### `analyze_node_similarity_clustering.py`
Node similarity analysis and cluster-based GPR:
- Node similarity calculation using Euclidean distance
- Hierarchical clustering visualization
- Cluster aggregation and proportion calculation
- Cluster-level and node-level GP forecasting
- Comparison of aggregated vs. individual node predictions


## Dataset Generation

The `dataset_generation/simulation_generation.py` module provides utilities for generating synthetic water distribution network data using the WNTR (Water Network Tool for Resilience) library.

### Key Functions

- `generate_single_wntr_Net1_simulation()`: Generates a single simulation for Net1 network
- `generate_wntr_simulation()`: General-purpose simulation generator

### Simulation Features

- **Demand patterns**: Daily, weekly, and seasonal variations
- **Leak scenarios**: Configurable leak nodes, areas, and timing
- **Noise injection**: Realistic measurement noise
- **Control strategies**: Tank and pump control variants

## Dependencies

### Core Libraries
- **Python 3.7+**
- **PyTorch** (>=1.8.0): Deep learning framework
- **GPyTorch** (>=1.5.0): Gaussian Process library built on PyTorch
- **scikit-learn** (>=0.24.0): Machine learning utilities and GPR implementation
- **WNTR** (Water Network Tool for Resilience): Water distribution network simulation
- **NumPy**: Numerical computations
- **Matplotlib**: Visualization
- **SciPy**: Scientific computing and statistics


## Key Features

### 1. Uncertainty Quantification
All GP models provide:
- **Predictive mean**: Point forecasts
- **Predictive variance**: Uncertainty estimates
- **Confidence intervals**: 95% prediction intervals
- **Full distributions**: Complete predictive distributions

### 2. Kernel Engineering
Extensive kernel experimentation:
- **Standard kernels**: RBF, Matern, Periodic, Linear, etc.
- **Composite kernels**: Additive, multiplicative, scaled combinations
- **Specialized kernels**: Spectral Mixture, Custom Periodic Phase
- **Multi-task kernels**: For simultaneous multi-node modeling

### 3. Feature Engineering
- **Autoregressive features**: Lag-based time series features
- **FFT features**: Frequency domain representations
- **PCA reduction**: Dimensionality reduction for efficiency
- **Temporal aggregation**: Weekly, daily aggregations

### 4. Evaluation Metrics
- **Point prediction**: MSE, MAE, RMSE
- **Uncertainty calibration**: Coverage probability, calibration error
- **Distribution metrics**: Negative log predictive density (NLPD)
- **Anomaly detection**: Z-score analysis, uncertainty thresholds

## Data Format

The scripts work with time series data representing:
- **Pressure values**: At network nodes over time
- **Time steps**: Typically 15-minute intervals
- **Simulation duration**: Days to weeks of data
- **Leak scenarios**: Optional leak events for anomaly detection

## Notes

- Most scripts are research/experimental code and may require customization for specific use cases
- Scripts use synthetic data generated on-the-fly; no pre-generated datasets are required