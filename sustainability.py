
from typing import Literal, Dict

EMISSION_FACTORS = {
    "ICE": 0.192,     # kg CO2 per km (approx car/van)
    "Hybrid": 0.120,  # kg/km
    "EV": 0.050       # kg/km (depends on grid carbon intensity)
}

FUEL_L_PER_KM = {
    "ICE": 0.10,    # 10L/100km
    "Hybrid": 0.06,
    "EV": 0.0
}

def route_impact(total_km: float, vehicle_type: Literal["ICE","Hybrid","EV"]) -> Dict[str,float]:
    co2 = EMISSION_FACTORS.get(vehicle_type, 0.18) * total_km
    fuel = FUEL_L_PER_KM.get(vehicle_type, 0.1) * total_km
    return {"distance_km": total_km, "fuel_l": fuel, "co2_kg": co2}
