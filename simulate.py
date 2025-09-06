
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Tuple, List, Dict

rng = np.random.default_rng(42)

@dataclass
class VehicleSpec:
    id: str
    capacity: int
    speed_kmph: float
    type: str  # "ICE" | "EV" | "Hybrid"

def _random_points(n, lat0=12.97, lon0=77.59, span_km=6.0):
    # Approximate deg per km (valid near equator-ish for demo)
    dlat = span_km / 110.574
    dlon = span_km / 111.320
    lats = lat0 + (rng.random(n) - 0.5) * dlat
    lons = lon0 + (rng.random(n) - 0.5) * dlon
    return lats, lons

def haversine_km(lat1, lon1, lat2, lon2):
    # vectorized
    R = 6371.0
    lat1 = np.radians(lat1); lon1 = np.radians(lon1)
    lat2 = np.radians(lat2); lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
    c = 2*np.arctan2(np.sqrt(a), np.sqrt(1-a))
    return R*c

def simulate_scenario(n_customers: int = 15, n_vehicles: int = 4, seed: int = 42):
    rng = np.random.default_rng(seed)
    # depot location in center
    depot_lat, depot_lon = _random_points(1, span_km=0)[0][0], _random_points(1, span_km=0)[1][0]
    # customers
    clat, clon = _random_points(n_customers, span_km=8.0)
    demand = rng.integers(1, 6, size=n_customers)
    # service windows: open at minute 0..120, duration 120..360
    open_min = rng.integers(0, 120, size=n_customers)
    close_min = open_min + rng.integers(90, 240, size=n_customers)
    service_min = rng.integers(5, 15, size=n_customers)

    customers = pd.DataFrame({
        "cust_id":[f"C{i+1}" for i in range(n_customers)],
        "lat":clat, "lon":clon,
        "demand":demand,
        "tw_open":open_min,
        "tw_close":close_min,
        "service_min":service_min
    })

    # vehicles
    veh = []
    for i in range(n_vehicles):
        vtype = ["ICE","EV","Hybrid"][i % 3]
        veh.append(VehicleSpec(id=f"V{i+1}", capacity=15, speed_kmph=float(25 + 5*(i%3)), type=vtype))
    vehicles = pd.DataFrame([vars(v) for v in veh])
    depots = pd.DataFrame([{"depot_id":"D1","lat":depot_lat,"lon":depot_lon}])

    # distance & travel time matrix
    all_nodes = pd.concat([pd.DataFrame([{"id":"D1","lat":depot_lat,"lon":depot_lon}]),
                           customers.rename(columns={"cust_id":"id"})[["id","lat","lon"]]], ignore_index=True)
    n = len(all_nodes)
    dist_km = np.zeros((n,n))
    for i in range(n):
        dist_km[i] = haversine_km(all_nodes.loc[i,"lat"], all_nodes.loc[i,"lon"],
                                  all_nodes["lat"].values, all_nodes["lon"].values)
    # base speed = 30 km/h -> travel minutes
    travel_min = (dist_km / 30.0) * 60.0

    return customers, vehicles, depots, dist_km, travel_min

if __name__ == "__main__":
    cust, veh, dep, dkm, tmin = simulate_scenario()
    print(cust.head())
    print(veh.head())
