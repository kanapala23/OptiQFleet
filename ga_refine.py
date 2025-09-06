import numpy as np

def _route_length_km(route, dist_km):
    d = 0.0
    for a, b in zip(route[:-1], route[1:]):
        d += float(dist_km[a, b])
    return d

def _two_opt(route, dist_km):
    # Simple 2-opt for single route
    best = route[:]
    best_len = _route_length_km(best, dist_km)
    improved = True
    while improved:
        improved = False
        for i in range(1, len(best)-2):
            for j in range(i+1, len(best)-1):
                if j - i == 1:
                    continue
                new = best[:i] + best[i:j][::-1] + best[j:]
                new_len = _route_length_km(new, dist_km)
                if new_len + 1e-9 < best_len:
                    best, best_len = new, new_len
                    improved = True
                    break
            if improved:
                break
    return best

def ga_refine_routes(routes_simple, dist_km, iterations=30):
    """
    Very lightweight GA-ish improvement: apply 2-opt to each vehicle path independently.
    Keeps depot (0) at start/end.
    """
    improved = {}
    for veh, path in routes_simple.items():
        if len(path) <= 3:
            improved[veh] = path
            continue
        # Keep depot endpoints, 2-opt inner sequence
        inner = path[1:-1]
        if len(inner) > 2:
            # build route for 2-opt including depots for distance eval
            route = [0] + inner + [0]
            route2 = _two_opt(route, dist_km)
            improved[veh] = route2
        else:
            improved[veh] = path
    return improved
