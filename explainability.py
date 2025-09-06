# app/utils/explainability.py

import json
from typing import Dict, List

def explain_solution(metrics: Dict, weights: Dict, constraints: Dict) -> str:
    """
    Build a short human-readable explanation of the solution.
    This function is defensive: it fills missing weight keys with 0.
    """
    # ensure keys exist (provide defaults)
    default_weights = {"distance": 0.0, "time": 0.0, "fuel": 0.0, "co2": 0.0, "fairness": 0.0}
    w = {**default_weights, **(weights or {})}

    parts = []
    parts.append(
        f"We optimized a weighted objective with weights: distance={w['distance']}, "
        f"time={w['time']}, fuel={w['fuel']}, CO2={w['co2']}, fairness={w.get('fairness', 0.0)}."
    )

    # constraints summary
    if constraints:
        if isinstance(constraints, dict):
            applied = [k for k, v in constraints.items() if v]
        elif isinstance(constraints, (list, tuple, set)):
            applied = list(constraints)
        else:
            applied = []
        if applied:
            parts.append("Constraints applied: " + ", ".join(applied) + ".")

    # basic metric summary
    try:
        dist = metrics.get("distance_km", None)
        time_min = metrics.get("time_min", None)
        fuel = metrics.get("fuel_total_l", None)
        co2 = metrics.get("co2_total_kg", None)
        if dist is not None and time_min is not None:
            parts.append(f"Total distance {dist:.1f} km, ETA {time_min:.0f} min.")
        if fuel is not None and co2 is not None:
            parts.append(f"Fuel {fuel:.2f} L, CO₂ {co2:.2f} kg.")
    except Exception:
        # If metrics are not in expected format, ignore gracefully
        pass

    return " ".join(parts)


def export_metrics(path: str, metrics: Dict, assignment: Dict, routes: Dict):
    out = {"metrics": metrics, "assignment": assignment, "routes": routes}
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
