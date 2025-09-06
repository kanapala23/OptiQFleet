

import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium

from app.data.simulate import simulate_scenario
from app.optimization.or_tools_vrp import solve_vrp
from app.optimization.qaoa_assign import qaoa_assign
from app.optimization.quantum_vrp import quantum_small_vrp
from app.optimization.ga_refine import ga_refine_routes
from app.utils.sustainability import route_impact
from app.utils.explainability import explain_solution, export_metrics
from app.utils.multiobjective import score_multiobjective
from app.ml.demand_predictor import SimpleDemandPredictor

st.set_page_config(page_title="Quantum + Classical Fleet Optimizer", layout="wide")

st.title("OptiQFleet")
st.caption("Adaptive hybrid (Quantum + Classical) • Multi-objective • Constraints • Sustainability • Explainable • ML demand • GA refinement • Dynamic re-routing")

# Sidebar
with st.sidebar:
    st.header("Scenario")
    n_customers = st.slider("Customers", 6, 40, 15, 1)
    n_vehicles = st.slider("Vehicles", 2, 10, 4, 1)
    seed = st.number_input("Random seed", 0, 9999, 42, 1)

    st.header("Objective Weights")
    w_distance = st.slider("Weight: Distance", 0.0, 1.0, 0.0, 0.05)
    w_time = st.slider("Weight: Time", 0.0, 1.0, 0.4, 0.05)
    w_fuel = st.slider("Weight: Fuel", 0.0, 1.0, 0.2, 0.05)
    w_co2  = st.slider("Weight: CO₂",  0.0, 1.0, 0.2, 0.05)
    w_fair = st.slider("Weight: Fairness (std dist)", 0.0, 1.0, 0.2, 0.05)

    st.header("Dynamics")
    add_order = st.checkbox("Simulate new urgent order")
    traffic_spike = st.checkbox("Traffic spike (+20% travel time)")
    breakdown = st.checkbox("Simulate vehicle breakdown (Vehicle 1)")

    st.header("Adaptive Hybrid")
    mode = st.selectbox("Solver Mode", ["Auto (Adaptive)", "Quantum (Tiny VRP)", "Hybrid (QAOA + OR)", "Classical (OR-Tools)"])

    if st.button("Generate / Refresh Scenario"):
        st.session_state._refresh = True

# Auto refresh when sliders/seed change
scenario_key = (n_customers, n_vehicles, seed)
if "scenario_key" not in st.session_state or st.session_state.scenario_key != scenario_key:
    st.session_state._refresh = True
    st.session_state.scenario_key = scenario_key

# Generate scenario 
if st.session_state.get("_refresh", True):
    customers, vehicles, depots, dist_km, travel_min = simulate_scenario(
        n_customers, n_vehicles, seed=seed
    )
    st.session_state.customers = customers
    st.session_state.vehicles = vehicles
    st.session_state.depots = depots
    st.session_state.dist_km = dist_km
    st.session_state.travel_min = travel_min
    st.session_state._refresh = False

customers = st.session_state.customers.copy()
vehicles = st.session_state.vehicles.copy()
depots = st.session_state.depots.copy()
dist_km = st.session_state.dist_km.copy()
travel_min = st.session_state.travel_min.copy()

# Apply dynamics
if traffic_spike:
    travel_min = travel_min * 1.2

if add_order:
    new = customers.iloc[0].copy()
    new["cust_id"] = f"C{len(customers)+1}"
    new["lat"] = customers["lat"].mean() + 0.001
    new["lon"] = customers["lon"].mean() + 0.001
    new["demand"] = max(1, int(customers["demand"].mean()))
    new["tw_open"] = 30
    new["tw_close"] = 120
    new["service_min"] = 8
    customers = pd.concat([customers, pd.DataFrame([new])], ignore_index=True)

if breakdown:
    if len(vehicles) > 0:
        vehicles.loc[0, "capacity"] = 0  # force no assignments

#Demand prediction (ML) 
predictor = SimpleDemandPredictor()
predictor.fit(customers["demand"].values)
pred_demand = predictor.predict(customers["demand"].values, seed=seed)
demand_for_solver = pred_demand

# Assignment cost for QAOA assign stage
depot_to_cust_km = dist_km[0, 1:]
veh_type_factor = vehicles["type"].map({"ICE":1.0, "Hybrid":0.8, "EV":0.6}).values
cost_matrix = np.stack([depot_to_cust_km / max(1e-6, veh_type_factor[v]) for v in range(len(vehicles))], axis=1)

assign = qaoa_assign(cost_matrix, demand_for_solver, vehicles["capacity"].values.astype(int))

# choosing solver
def pick_mode(nc, forced_mode):
    if forced_mode == "Quantum (Tiny VRP)":
        return "quantum"
    if forced_mode == "Hybrid (QAOA + OR)":
        return "hybrid"
    if forced_mode == "Classical (OR-Tools)":
        return "classical"
    if nc <= 8:
        return "quantum"
    elif nc <= 25:
        return "hybrid"
    else:
        return "classical"

solver_mode = pick_mode(len(customers), mode)

# solving baseline
service_min = customers["service_min"].values
time_windows = customers[["tw_open","tw_close"]].values
vehicle_cap = vehicles["capacity"].values.astype(int)

if solver_mode == "quantum":
    routes_simple = quantum_small_vrp(travel_min, demand_for_solver, service_min, time_windows, vehicle_cap)
    routes_detailed = {}
    for veh, seq in routes_simple.items():
        t = 0
        steps = []
        load = 0
        for i, node in enumerate(seq):
            steps.append({"node": node, "arrival_min": t, "load": load})
            if i < len(seq)-1:
                nxt = seq[i+1]
                t += int(travel_min[node, nxt])
                if nxt != 0:
                    load += int(demand_for_solver[nxt-1])
        routes_detailed[veh] = steps
else:
    data, routes_detailed, routes_simple = solve_vrp(travel_min, demand_for_solver, service_min, time_windows, vehicle_cap)

# for ga refinement layer
routes_refined = ga_refine_routes(routes_simple, dist_km, iterations=30)

# for KPIS
def kpis(routes):
    total_dist_km = 0.0
    total_time_min = 0.0
    vehicle_dist = []
    impacts = []
    for vi, (veh, path) in enumerate(routes.items()):
        d_km = 0.0
        t_min = 0.0
        for a, b in zip(path[:-1], path[1:]):
            d_km += float(dist_km[a, b])
            t_min += float(travel_min[a, b])
        total_dist_km += d_km
        total_time_min += t_min
        vehicle_dist.append(d_km)
        vtype = vehicles.iloc[min(vi, len(vehicles)-1)]["type"]
        impacts.append(route_impact(d_km, vtype))
    fuel_total = sum(x["fuel_l"] for x in impacts)
    co2_total = sum(x["co2_kg"] for x in impacts)
    return total_dist_km, total_time_min, fuel_total, co2_total, vehicle_dist

base_dist, base_time, base_fuel, base_co2, base_vdist = kpis(routes_simple)
ref_dist,  ref_time,  ref_fuel,  ref_co2,  ref_vdist  = kpis(routes_refined)

weights = {"distance": w_distance, "time": w_time, "fuel": w_fuel, "co2": w_co2, "fairness": w_fair}
base_score = score_multiobjective(base_time, base_fuel, base_co2, base_vdist, weights)
ref_score  = score_multiobjective(ref_time,  ref_fuel,  ref_co2,  ref_vdist,  weights)

# for Map visualisation
col1, col2 = st.columns([2,1])

with col1:
    depot_lat = depots.loc[0,"lat"] if "lat" in depots else customers["lat"].mean()
    depot_lon = depots.loc[0,"lon"] if "lon" in depots else customers["lon"].mean()
    m = folium.Map(location=[depot_lat, depot_lon], zoom_start=12)

    colors = ["red","blue","green","purple","orange","darkred","cadetblue","black","darkblue","darkgreen"]
    folium.Marker([depot_lat, depot_lon], tooltip="Depot D1", icon=folium.Icon(color="black")).add_to(m)

    for _, row in customers.iterrows():
        folium.CircleMarker([row.lat,row.lon], radius=5,
                            tooltip=f"{row.cust_id} d={row.demand} tw=({row.tw_open},{row.tw_close})").add_to(m)

    for vi, (veh_name, route) in enumerate(routes_refined.items()):
        coords = []
        for a, b in zip(route[:-1], route[1:]):
            lat_a = depot_lat if a == 0 else customers.iloc[a-1].lat
            lon_a = depot_lon if a == 0 else customers.iloc[a-1].lon
            coords.append([lat_a, lon_a])
        coords.append([depot_lat, depot_lon])
        folium.PolyLine(coords, color=colors[vi % len(colors)], weight=4, tooltip=f"{veh_name} (refined)").add_to(m)

    st_folium(m, height=650, width=None)

    # table for vechicle route is displayed as grid under map. 2 tables in a row.
    st.subheader("Vehicle Schedules")
    try:
        data, routes_detailed_baseline, _ = solve_vrp(travel_min, demand_for_solver, service_min, time_windows, vehicle_cap)
    except Exception:
        routes_detailed_baseline = {}

    veh_list = list(routes_detailed_baseline.keys())
    col_left, col_right = st.columns(2)

    for i, veh in enumerate(veh_list):
        rows = []
        for step in routes_detailed_baseline[veh]:
            rows.append({
                "Node": "Depot" if step["node"] == 0 else f"C{step['node']}",
                "Arrival (min)": step.get("arrival_min", "-"),
                "Load": step.get("load", "-"),
            })

        if i % 2 == 0:
            with col_left:
                st.markdown(f"### 🚚{veh}")
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            with col_right:
                st.markdown(f"### 🚚 {veh}")
                st.dataframe(pd.DataFrame(rows), use_container_width=True)

with col2:
    st.subheader("KPIs (Refined)")
    st.metric("Total Distance (km)", f"{ref_dist:.1f}")
    st.metric("Total ETA (min)", f"{ref_time:.0f}")
    st.metric("Fuel (L)", f"{ref_fuel:.2f}")
    st.metric("CO₂ (kg)", f"{ref_co2:.2f}")
    st.metric("Multi-Obj Score ↓", f"{ref_score:.2f}")

    st.write("**Compare vs Baseline**")
    st.write(f"- Distance: {base_dist:.1f} → **{ref_dist:.1f}** km")
    st.write(f"- Time: {base_time:.0f} → **{ref_time:.0f}** min")
    st.write(f"- Fuel: {base_fuel:.2f} → **{ref_fuel:.2f}** L")
    st.write(f"- CO₂: {base_co2:.2f} → **{ref_co2:.2f}** kg")
    st.write(f"- Score: {base_score:.2f} → **{ref_score:.2f}** (lower better)")

    constraints = {"capacity": True, "time_windows": True}
    metrics = {
        "distance_km": float(ref_dist),
        "time_min": float(ref_time),
        "fuel_total_l": float(ref_fuel),
        "co2_total_kg": float(ref_co2),
        "violations": 0,
        "co2_saved_kg": max(0.0, base_co2 - ref_co2),
        "co2_saved_pct": (0.0 if base_co2 <= 1e-9 else max(0.0, (base_co2 - ref_co2) / base_co2 * 100.0)),
        "co2_baseline_kg": float(base_co2),
    }
    exp = explain_solution(metrics, weights, constraints)
    st.write("**Why these routes?**")
    st.write(exp)

    if st.button("Export metrics.json"):
        export_metrics("metrics.json", metrics, assign, routes_refined)
        st.success("Exported metrics.json to working directory.")

st.markdown("---")
st.caption("Adaptive hybrid: quantum placeholder for tiny VRP; QAOA assignment + OR-Tools routing; GA 2-opt refinement; ML demand; multi-objective scoring.")
