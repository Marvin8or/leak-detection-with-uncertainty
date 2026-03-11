"""
Dataset Generation Module.

This module provides utilities for generating synthetic water distribution network
simulations for training and evaluating Gaussian Process models.
"""

from dataset_generation.simulation_generation import (
    generate_wntr_simulation,
    generate_single_wntr_Net1_simulation,
    modify_baseline_pattern,
)

__all__ = [
    "generate_wntr_simulation",
    "generate_single_wntr_Net1_simulation",
    "modify_baseline_pattern",
]
