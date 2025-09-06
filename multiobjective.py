import numpy as np

def fairness_std_km(vehicle_dist_km):
    if len(vehicle_dist_km) == 0:
        return 0.0
    return float(np.std(vehicle_dist_km))

def score_multiobjective(total_time_min, total_fuel_l, total_co2_kg, vehicle_dist_km, weights):
    """
    weights: dict with 'time','fuel','co2','fairness' in [0,1]. Should sum ~1 (not strictly required).
    """
    w_time = float(weights.get("time", 0.4))
    w_fuel = float(weights.get("fuel", 0.2))
    w_co2  = float(weights.get("co2",  0.2))
    w_fair = float(weights.get("fairness", 0.2))
    fairness = fairness_std_km(vehicle_dist_km)
    return (w_time * float(total_time_min)
          + w_fuel * float(total_fuel_l)
          + w_co2  * float(total_co2_kg)
          + w_fair * fairness)
