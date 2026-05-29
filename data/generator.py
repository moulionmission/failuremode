"""
data/generator.py
Generates realistic industrial machinery failure datasets.
Three built-in scenarios + CSV upload support.
"""

import pandas as pd
import numpy as np
from scipy.stats import weibull_min

SCENARIOS = {
    "warehouse_conveyor": {
        "name": "Warehouse Conveyor Belts",
        "description": "Amazon-style fulfillment center conveyor system. 500 units tracked over 36 months.",
        "company_context": "Large e-commerce fulfillment center",
        "failure_types": {
            1: "Motor Burnout",
            2: "Belt Tear",
            3: "Sensor Malfunction",
        },
        "n": 500,
        "max_time": 36,
        "unit": "months",
    },
    "wind_turbine": {
        "name": "Wind Turbine Components",
        "description": "Offshore wind farm. 300 turbines tracked over 60 months.",
        "company_context": "Offshore wind energy operator",
        "failure_types": {
            1: "Gearbox Failure",
            2: "Blade Fatigue",
            3: "Generator Fault",
        },
        "n": 300,
        "max_time": 60,
        "unit": "months",
    },
    "factory_robot": {
        "name": "Factory Robotic Arms",
        "description": "Automotive assembly plant. 400 robotic arms tracked over 48 months.",
        "company_context": "Automotive manufacturing plant",
        "failure_types": {
            1: "Hydraulic Leak",
            2: "Joint Wear",
            3: "Electrical Fault",
        },
        "n": 400,
        "max_time": 48,
        "unit": "months",
    },
}

def generate_dataset(scenario_key: str, seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic competing risks dataset.
    Each unit can fail from one of 3 causes, or be censored (still running).

    Uses Weibull distributions for realistic failure time modeling —
    the industry standard in reliability engineering.
    """
    np.random.seed(seed)
    sc = SCENARIOS[scenario_key]
    n  = sc["n"]
    T  = sc["max_time"]

    # Weibull parameters per failure type (shape, scale)
    # Shape > 1 = wear-out failures (increasing hazard)
    # Shape < 1 = early-life failures (decreasing hazard)
    if scenario_key == "warehouse_conveyor":
        params = {
            1: (1.8, 28),   # Motor: wear-out, mean ~25mo
            2: (1.2, 40),   # Belt: moderate wear, mean ~37mo
            3: (0.9, 35),   # Sensor: early life + random
        }
    elif scenario_key == "wind_turbine":
        params = {
            1: (2.1, 50),   # Gearbox: strong wear-out
            2: (1.5, 55),   # Blade: fatigue
            3: (0.8, 45),   # Generator: early life
        }
    else:  # factory_robot
        params = {
            1: (1.6, 40),   # Hydraulic: wear-out
            2: (2.2, 45),   # Joint: strong wear-out
            3: (1.0, 38),   # Electrical: random (exponential)
        }

    # Covariates
    age_years   = np.random.uniform(0, 5, n)          # machine age at study start
    load_pct    = np.random.uniform(60, 100, n)        # operating load %
    maintenance = np.random.binomial(1, 0.4, n)        # preventive maintenance program
    temp_zone   = np.random.choice([0, 1], n)          # hot/cold environment

    records = []
    for i in range(n):
        # Generate latent failure time for each cause
        times = {}
        for cause, (shape, scale) in params.items():
            # Covariates shift the scale (accelerated failure time)
            adj = scale
            adj *= (1 + 0.3 * maintenance[i])          # maintenance delays failure
            adj *= (1 - 0.15 * (age_years[i] / 5))     # older machines fail sooner
            adj *= (1 - 0.1 * (load_pct[i] - 80) / 20) # high load accelerates failure
            adj *= (1 + 0.1 * temp_zone[i])             # temperature effect
            adj = max(adj, 5)

            t = weibull_min.rvs(shape, scale=adj, size=1)[0]
            times[cause] = t

        # The first failure wins (competing risks)
        first_cause = min(times, key=times.get)
        first_time  = times[first_cause]

        # Administrative censoring at max_time
        if first_time > T:
            obs_time = T
            event    = 0  # censored (still running)
        else:
            obs_time = first_time
            event    = first_cause

        records.append({
            "unit_id":        i + 1,
            "time":           round(obs_time, 2),
            "event":          event,
            "age_years":      round(age_years[i], 1),
            "load_pct":       round(load_pct[i], 1),
            "maintenance":    maintenance[i],
            "temp_zone":      temp_zone[i],
        })

    df = pd.DataFrame(records)
    df["event_label"] = df["event"].map(
        {0: "Censored (running)", **sc["failure_types"]}
    )
    return df


def get_failure_labels(scenario_key: str) -> dict:
    return SCENARIOS[scenario_key]["failure_types"]
