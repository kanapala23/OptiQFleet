# app/optimization/quantum_vrp.py
import numpy as np
from typing import Dict

def quantum_small_vrp(dist_mat, demand, service_min, time_windows, vehicle_cap) -> Dict[str, list]:
    """
    Robust tiny-quantum placeholder for very small VRP instances.

    - dist_mat: square matrix (N_nodes x N_nodes) where node=0 is depot and 1..M are customers.
    - demand: array-like of length M (may be longer/shorter; will be clipped to matrix size-1).
    - service_min, time_windows: kept for signature compatibility (not used heavily here).
    - vehicle_cap: list/array of vehicle capacities.

    Returns:
        routes_simple: dict mapping "Vehicle i" -> [0, c1, c2, ..., 0]
    """
    # Defensive conversions
    dist = np.asarray(dist_mat)
    if dist.ndim != 2 or dist.shape[0] != dist.shape[1]:
        raise ValueError("dist_mat must be a square matrix (nodes x nodes).")

    n_nodes = dist.shape[0]          # includes depot
    n_customers_from_matrix = max(0, n_nodes - 1)  # 0 is depot
    demand = np.asarray(demand, dtype=int)

    # Clip demand length to available customers (if demand longer, trim; if shorter, pad with mean)
    if len(demand) < n_customers_from_matrix:
        if len(demand) == 0:
            demand = np.ones(n_customers_from_matrix, dtype=int)
        else:
            pad_len = n_customers_from_matrix - len(demand)
            pad_vals = int(np.clip(int(demand.mean()), 1, 10))
            demand = np.concatenate([demand, np.full(pad_len, pad_vals, dtype=int)])
    elif len(demand) > n_customers_from_matrix:
        demand = demand[:n_customers_from_matrix]

    n_customers = n_customers_from_matrix
    n_vehicles = max(1, int(len(vehicle_cap)))

    # customer indices according to matrix: [1 .. n_customers]
    customers = list(range(1, n_customers + 1))

    # Simple greedy assignment by nearest depot distance while respecting capacity
    cap_left = [int(c) for c in vehicle_cap]
    # If vehicle caps shorter than n_vehicles, pad with large caps
    if len(cap_left) < n_vehicles:
        cap_left += [int(np.max(cap_left) if cap_left else 1000)] * (n_vehicles - len(cap_left))

    routes = {f"Vehicle {i+1}": [0] for i in range(n_vehicles)}

    # Precompute a simple score: distance from depot to customer (use dist matrix safely)
    depot_to_custom = []
    for c in customers:
        try:
            depot_to_custom.append(float(dist[0, c]))
        except Exception:
            # fallback if index invalid (shouldn't happen now)
            depot_to_custom.append(float(np.inf))

    # Assign each customer greedily to the vehicle with capacity and lowest depot distance (simple)
    for idx, c in enumerate(customers):
        assigned = False
        # sort vehicles by remaining capacity descending then by index to stabilize
        veh_order = sorted(range(n_vehicles), key=lambda v: (-cap_left[v], v))
        for v in veh_order:
            if cap_left[v] - int(demand[idx]) >= 0:
                routes[f"Vehicle {v+1}"].append(c)
                cap_left[v] -= int(demand[idx])
                assigned = True
                break
        if not assigned:
            # If none can fit (capacity exhausted), assign to vehicle with largest remaining capacity (may violate)
            v = int(np.argmax(cap_left))
            routes[f"Vehicle {v+1}"].append(c)
            cap_left[v] -= int(demand[idx])

    # Ensure every route ends at depot
    for k in list(routes.keys()):
        if routes[k] == [] or routes[k][-1] != 0:
            routes[k].append(0)

    return routes
