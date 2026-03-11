# -*- coding: utf-8 -*-
"""
Water Distribution Network Simulation Generation Module.

This module provides utilities for generating synthetic water distribution network
simulations using the WNTR (Water Network Tool for Resilience) library. It supports
configurable demand patterns, leak scenarios, tank controls, and noise injection.

Created on Fri Sep 26 12:32:00 2025
@author: gabri
"""

import wntr
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Tuple


def generate_wntr_simulation(
    inp_file: str,
    sim_duration_seconds: float,
    timestep: float,
    base_daily_pattern: List[float],
    pattern_timestep: float,
    monthly_multiplier: float,
    leak_node: str,
    leak_area: float,
    leak_start_time_seconds: float,
    leak_end_time_seconds: float,
    noise_std: float,
) -> Dict[str, any]:
    """
    Generate multiple WNTR simulations with different tank control strategies.

    This function creates water distribution network simulations with configurable
    demand patterns, leak scenarios, and control strategies. It runs simulations
    for three control variants: low, medium, and high tank levels.

    Args:
        inp_file: Path to the WNTR network input file (.inp format).
        sim_duration_seconds: Total simulation duration in seconds.
        timestep: Hydraulic timestep in seconds.
        base_daily_pattern: List of demand multipliers for a daily pattern.
        pattern_timestep: Timestep for the demand pattern in seconds.
        monthly_multiplier: Seasonal multiplier for monthly demand variation.
        leak_node: Node ID where the leak occurs.
        leak_area: Leak area in square meters.
        leak_start_time_seconds: Start time of leak in seconds.
        leak_end_time_seconds: End time of leak in seconds.
        noise_std: Standard deviation of noise to add to demand pattern.

    Returns:
        Dictionary mapping control variant names to simulation results.
        Keys are "Control_low", "Control_med", "Control_high".

    Example:
        >>> results = generate_wntr_simulation(
        ...     inp_file="network.inp",
        ...     sim_duration_seconds=2592000,  # 30 days
        ...     timestep=900,  # 15 minutes
        ...     base_daily_pattern=[1.0, 1.2, 1.4, ...],
        ...     pattern_timestep=3600,
        ...     monthly_multiplier=1.0,
        ...     leak_node="22",
        ...     leak_area=0.001,
        ...     leak_start_time_seconds=2160000,
        ...     leak_end_time_seconds=2592000,
        ...     noise_std=0.1
        ... )
    """
    # Time-of-day multipliers for demand variation
    (
        morning_multiplier,
        afternoon_multiplier,
        evening_multiplier,
        night_multiplier,
    ) = (1.3, 1.2, 1.5, 1.0)

    baseline_daily_pattern = np.copy(base_daily_pattern)

    # Apply time-of-day multipliers to daily pattern
    baseline_daily_pattern[0:7] = (
        baseline_daily_pattern[0:7] * night_multiplier
    )
    baseline_daily_pattern[7:14] = (
        baseline_daily_pattern[7:14] * morning_multiplier
    )
    baseline_daily_pattern[14:21] = (
        baseline_daily_pattern[14:21] * afternoon_multiplier
    )
    baseline_daily_pattern[21:] = (
        baseline_daily_pattern[21:] * evening_multiplier
    )

    # Generate monthly pattern with weekday/weekend variation
    baseline_monthly_pattern = []
    num_days = int(sim_duration_seconds / 24 / 3600)
    for day in range(num_days):
        if day % 7 < 5:  # Weekday
            baseline_monthly_pattern.extend(baseline_daily_pattern)
        else:  # Weekend: 20% less demand
            baseline_monthly_pattern.extend(
                [p * 0.8 for p in baseline_daily_pattern]
            )

    # Apply monthly/seasonal multiplier
    baseline_monthly_pattern = (
        np.array(baseline_monthly_pattern) * monthly_multiplier
    )

    # Network control configuration
    tank_name = "2"
    pump_name = "9"

    # Tank control variants: low, medium, high levels
    controls = {
        "low": {
            "initial_level_frac": 0.55,
            "low_level_frac": 0.4,
            "high_level_frac": 0.7,
        },
        "med": {
            "initial_level_frac": 0.75,
            "low_level_frac": 0.6,
            "high_level_frac": 0.9,
        },
        "high": {
            "initial_level_frac": 0.85,
            "low_level_frac": 0.7,
            "high_level_frac": 0.99,
        },
    }

    results = {}

    # Run simulation for each control variant
    for control_variant in controls.keys():
        sim_wn = wntr.network.WaterNetworkModel(inp_file)

        # Configure simulation options
        sim_wn.options.time.duration = sim_duration_seconds
        sim_wn.options.time.hydraulic_timestep = timestep
        sim_wn.options.time.pattern_timestep = pattern_timestep
        sim_wn.options.time.report_timestep = timestep
        sim_wn.options.hydraulic.demand_model = "DD"

        # Apply demand pattern with noise
        pattern_with_noise = baseline_monthly_pattern + np.random.normal(
            loc=0.0, scale=noise_std, size=len(baseline_monthly_pattern)
        )
        pattern_with_noise[pattern_with_noise < 0] = 0  # Ensure non-negative

        sim_wn.add_pattern(control_variant, pattern_with_noise)

        # Assign pattern to all junctions
        for junction_name, junction in sim_wn.junctions():
            junction.demand_timeseries_list[0].pattern_name = control_variant

        # Set initial tank level
        tank_to_set = sim_wn.get_node(tank_name)
        tank_to_set.init_level = (
            controls[control_variant]["initial_level_frac"]
            * (tank_to_set.max_level - tank_to_set.min_level)
            + tank_to_set.min_level
        )

        # Configure pump control based on tank levels
        low_level = (
            controls[control_variant]["low_level_frac"]
            * (tank_to_set.max_level - tank_to_set.min_level)
            + tank_to_set.min_level
        )
        high_level = (
            controls[control_variant]["high_level_frac"]
            * (tank_to_set.max_level - tank_to_set.min_level)
            + tank_to_set.min_level
        )

        # Create pump control rules
        cond1 = wntr.network.controls.ValueCondition(
            tank_to_set, "level", "<", low_level
        )
        cond2 = wntr.network.controls.ValueCondition(
            tank_to_set, "level", ">", high_level
        )

        pump_to_control = sim_wn.get_link(pump_name)
        act1 = wntr.network.controls.ControlAction(
            pump_to_control, "status", wntr.network.LinkStatus.Open
        )
        act2 = wntr.network.controls.ControlAction(
            pump_to_control, "status", wntr.network.LinkStatus.Closed
        )

        rule1 = wntr.network.controls.Rule(cond1, act1, name="rule_open")
        rule2 = wntr.network.controls.Rule(cond2, act2, name="rule_close")

        sim_wn.add_control("pump_open_control", rule1)
        sim_wn.add_control("pump_close_control", rule2)

        # Add leak if specified
        if leak_area > 0.0:
            leak_node_obj = sim_wn.get_node(leak_node)
            leak_node_obj.add_leak(
                sim_wn,
                area=leak_area,
                start_time=leak_start_time_seconds,
                end_time=leak_end_time_seconds,
            )

        # Run the simulation
        sim = wntr.sim.WNTRSimulator(sim_wn)
        sim_results = sim.run_sim()

        if sim_results:
            simulation_name = f"Control_{control_variant}"
            results[simulation_name] = sim_results
            print(f"Successfully ran: {simulation_name}")
        else:
            print(f"Failed to run: Control_{control_variant}")

    return results


def modify_baseline_pattern(
    base_daily_pattern: List[float],
    sim_duration_seconds: float,
    monthly_multiplier: float,
    morning_multiplier: float = 1.3,
    afternoon_multiplier: float = 1.2,
    evening_multiplier: float = 1.5,
    night_multiplier: float = 1.0,
    weekend_multiplier: float = 0.8,
    noise_std: float = 0.0,
) -> np.ndarray:
    """
    Modify a baseline daily pattern with time-of-day and seasonal variations.

    This function takes a base daily demand pattern and applies:
    - Time-of-day multipliers (morning, afternoon, evening, night)
    - Weekday/weekend variations
    - Monthly/seasonal multipliers
    - Optional noise injection

    Args:
        base_daily_pattern: Base daily demand pattern (list of multipliers).
        sim_duration_seconds: Total simulation duration in seconds.
        monthly_multiplier: Seasonal multiplier for monthly demand variation.
        morning_multiplier: Multiplier for morning hours (default: 1.3).
        afternoon_multiplier: Multiplier for afternoon hours (default: 1.2).
        evening_multiplier: Multiplier for evening hours (default: 1.5).
        night_multiplier: Multiplier for night hours (default: 1.0).
        weekend_multiplier: Multiplier for weekend days (default: 0.8).
        noise_std: Standard deviation of noise to add (default: 0.0).

    Returns:
        NumPy array of modified demand pattern values for the entire simulation.

    Example:
        >>> pattern = modify_baseline_pattern(
        ...     base_daily_pattern=[1.0, 1.2, 1.4, ...],
        ...     sim_duration_seconds=2592000,
        ...     monthly_multiplier=1.0,
        ...     noise_std=0.1
        ... )
    """
    baseline_daily_pattern = np.copy(base_daily_pattern)

    # Apply time-of-day multipliers
    baseline_daily_pattern[0:7] = (
        baseline_daily_pattern[0:7] * night_multiplier
    )
    baseline_daily_pattern[7:14] = (
        baseline_daily_pattern[7:14] * morning_multiplier
    )
    baseline_daily_pattern[14:21] = (
        baseline_daily_pattern[14:21] * afternoon_multiplier
    )
    baseline_daily_pattern[21:] = (
        baseline_daily_pattern[21:] * evening_multiplier
    )

    # Generate monthly pattern with weekday/weekend variation
    baseline_monthly_pattern = []
    num_days = int(sim_duration_seconds / 24 / 3600)
    for day in range(num_days):
        if day % 7 < 5:  # Weekday
            baseline_monthly_pattern.extend(baseline_daily_pattern)
        else:  # Weekend
            baseline_monthly_pattern.extend(
                [p * weekend_multiplier for p in baseline_daily_pattern]
            )

    # Apply monthly/seasonal multiplier
    baseline_monthly_pattern = (
        np.array(baseline_monthly_pattern) * monthly_multiplier
    )

    # Add noise if specified
    if noise_std > 0.0:
        baseline_monthly_pattern = baseline_monthly_pattern + np.random.normal(
            loc=0.0, scale=noise_std, size=len(baseline_monthly_pattern)
        )
        baseline_monthly_pattern[
            baseline_monthly_pattern < 0
        ] = 0  # Ensure non-negative

    return baseline_monthly_pattern


def generate_single_wntr_Net1_simulation(
    inp_file: str,
    sim_duration_seconds: float,
    timestep: float,
    base_daily_pattern: List[float],
    pattern_timestep: float,
    monthly_multiplier: float,
    morning_multiplier: float,
    afternoon_multiplier: float,
    evening_multiplier: float,
    night_multiplier: float,
    weekend_multiplier: float,
    tank_controls: Dict[str, Dict[str, float]],
    leak_node: str,
    leak_area: float,
    leak_start_time_seconds: float,
    leak_end_time_seconds: float,
    noise_std: float,
) -> Optional[any]:
    """
    Generate a single WNTR simulation for Net1 network.

    This function creates a single water distribution network simulation with
    configurable demand patterns, tank controls, and leak scenarios. It's designed
    specifically for the Net1 network topology.

    Args:
        inp_file: Path to the WNTR network input file (.inp format).
        sim_duration_seconds: Total simulation duration in seconds.
        timestep: Hydraulic timestep in seconds.
        base_daily_pattern: List of demand multipliers for a daily pattern.
        pattern_timestep: Timestep for the demand pattern in seconds.
        monthly_multiplier: Seasonal multiplier for monthly demand variation.
        morning_multiplier: Multiplier for morning hours.
        afternoon_multiplier: Multiplier for afternoon hours.
        evening_multiplier: Multiplier for evening hours.
        night_multiplier: Multiplier for night hours.
        weekend_multiplier: Multiplier for weekend days.
        tank_controls: Dictionary with tank control parameters.
            Format: {"control_name": {"initial_level_frac": float,
                                     "low_level_frac": float,
                                     "high_level_frac": float}}
        leak_node: Node ID where the leak occurs.
        leak_area: Leak area in square meters.
        leak_start_time_seconds: Start time of leak in seconds.
        leak_end_time_seconds: End time of leak in seconds.
        noise_std: Standard deviation of noise to add to demand pattern.

    Returns:
        WNTR simulation results object, or None if simulation fails.

    Example:
        >>> result = generate_single_wntr_Net1_simulation(
        ...     inp_file="Net1.inp",
        ...     sim_duration_seconds=2592000,
        ...     timestep=900,
        ...     base_daily_pattern=[1.0, 1.2, 1.4, ...],
        ...     pattern_timestep=3600,
        ...     monthly_multiplier=1.0,
        ...     morning_multiplier=1.3,
        ...     afternoon_multiplier=1.2,
        ...     evening_multiplier=1.5,
        ...     night_multiplier=1.0,
        ...     weekend_multiplier=0.8,
        ...     tank_controls={"low": {"initial_level_frac": 0.55, ...}},
        ...     leak_node="22",
        ...     leak_area=0.001,
        ...     leak_start_time_seconds=2160000,
        ...     leak_end_time_seconds=2592000,
        ...     noise_std=0.1
        ... )
    """
    # Generate modified demand pattern
    pattern = modify_baseline_pattern(
        base_daily_pattern,
        sim_duration_seconds,
        monthly_multiplier,
        morning_multiplier=morning_multiplier,
        afternoon_multiplier=afternoon_multiplier,
        evening_multiplier=evening_multiplier,
        night_multiplier=night_multiplier,
        weekend_multiplier=weekend_multiplier,
        noise_std=noise_std,
    )

    # Network control configuration
    tank_name = "2"
    pump_name = "9"

    # Initialize WNTR network model
    sim_wn = wntr.network.WaterNetworkModel(inp_file)

    # Configure simulation options
    sim_wn.options.time.duration = sim_duration_seconds
    sim_wn.options.time.hydraulic_timestep = timestep
    sim_wn.options.time.pattern_timestep = pattern_timestep
    sim_wn.options.time.report_timestep = timestep
    sim_wn.options.hydraulic.demand_model = "DD"

    # Get control variant name
    control_variant = list(tank_controls.keys())[0]

    # Add demand pattern to network
    sim_wn.add_pattern(control_variant, pattern)

    # Assign pattern to all junctions
    for junction_name, junction in sim_wn.junctions():
        junction.demand_timeseries_list[0].pattern_name = control_variant

    # Set initial tank level
    tank_to_set = sim_wn.get_node(tank_name)
    tank_to_set.init_level = (
        tank_controls[control_variant]["initial_level_frac"]
        * (tank_to_set.max_level - tank_to_set.min_level)
        + tank_to_set.min_level
    )

    # Configure pump control based on tank levels
    low_level = (
        tank_controls[control_variant]["low_level_frac"]
        * (tank_to_set.max_level - tank_to_set.min_level)
        + tank_to_set.min_level
    )
    high_level = (
        tank_controls[control_variant]["high_level_frac"]
        * (tank_to_set.max_level - tank_to_set.min_level)
        + tank_to_set.min_level
    )

    # Create pump control rules
    cond1 = wntr.network.controls.ValueCondition(
        tank_to_set, "level", "<", low_level
    )
    cond2 = wntr.network.controls.ValueCondition(
        tank_to_set, "level", ">", high_level
    )

    pump_to_control = sim_wn.get_link(pump_name)
    act1 = wntr.network.controls.ControlAction(
        pump_to_control, "status", wntr.network.LinkStatus.Open
    )
    act2 = wntr.network.controls.ControlAction(
        pump_to_control, "status", wntr.network.LinkStatus.Closed
    )

    rule1 = wntr.network.controls.Rule(cond1, act1, name="rule_open")
    rule2 = wntr.network.controls.Rule(cond2, act2, name="rule_close")

    sim_wn.add_control("pump_open_control", rule1)
    sim_wn.add_control("pump_close_control", rule2)

    # Add leak if specified
    if leak_area > 0.0:
        leak_node_obj = sim_wn.get_node(leak_node)
        leak_node_obj.add_leak(
            sim_wn,
            area=leak_area,
            start_time=leak_start_time_seconds,
            end_time=leak_end_time_seconds,
        )

    # Run the simulation
    sim = wntr.sim.WNTRSimulator(sim_wn)
    sim_results = sim.run_sim()

    return sim_results


if __name__ == "__main__":
    # Example usage
    base_daily_pattern = [
        0.8, 0.7, 0.6, 0.5, 0.6, 0.8, 1.1, 1.3, 1.2, 1.1, 1.0, 1.1,
        1.2, 1.3, 1.2, 1.1, 1.2, 1.3, 1.5, 1.7, 1.6, 1.4, 1.2, 1.0,
    ]

    summer_mult = 1.5
    winter_mult = 0.8
    spring_mult = autumn_mult = 1.2

    junct_mult = {
        "10": 1.0, "11": 1.0, "12": 1.0, "13": 1.0,
        "21": 1.0, "22": 1.0, "23": 1.0, "31": 1.0, "32": 1.0,
    }

    simulation_result = generate_wntr_simulation(
        inp_file="../networks/Net1.inp",
        sim_duration_seconds=30 * 24 * 3600,
        timestep=15 * 60,
        base_daily_pattern=base_daily_pattern,
        pattern_timestep=3600,
        monthly_multiplier=winter_mult,
        leak_node="10",
        leak_area=0.001,
        leak_start_time_seconds=25 * 24 * 3600,
        leak_end_time_seconds=26 * 24 * 3600,
        noise_std=0.05,
    )

    print(simulation_result)

    # Visualize results
    plt.figure(figsize=(10, 7))
    control_lvl = "low"
    for junction_name in junct_mult.keys():
        plt.plot(
            simulation_result[f"Control_{control_lvl}"]
            .node["pressure"][junction_name]
            .values,
            label=f"Junction {junction_name} control {control_lvl}",
        )
    plt.plot(
        simulation_result[f"Control_{control_lvl}"]
        .node["pressure"]["2"]
        .values,
        label=f"Tank 2 control {control_lvl}",
    )

    plt.title("Tank Level Variation Across Simulations")
    plt.xlabel("Time (hours)")
    plt.ylabel("Tank Level (m)")
    plt.legend()
    plt.grid(True)
    plt.show()
