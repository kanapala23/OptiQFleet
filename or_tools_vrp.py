from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
import numpy as np
from typing import Dict, Tuple

def build_data_model(dist_min, demand, vehicle_capacities, service_min, time_windows, depot_index=0):
    data = {}
    data["time_matrix"] = dist_min.astype(int).tolist()
    data["demands"] = [0] + list(map(int, demand))
    data["vehicle_capacities"] = list(map(int, vehicle_capacities))
    data["num_vehicles"] = len(vehicle_capacities)
    data["depot"] = int(depot_index)
    data["service_min"] = [0] + list(map(int, service_min))
    data["time_windows"] = [(0, 10**6)] + [tuple(map(int, tw)) for tw in time_windows]
    return data

def solve_vrp(dist_min, demand, service_min, time_windows, vehicle_capacities):
    data = build_data_model(dist_min, demand, vehicle_capacities, service_min, time_windows)

    manager = pywrapcp.RoutingIndexManager(len(data["time_matrix"]),
                                           data["num_vehicles"],
                                           data["depot"])
    routing = pywrapcp.RoutingModel(manager)

    def time_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(data["time_matrix"][from_node][to_node]) + int(data["service_min"][from_node])

    transit_callback_index = routing.RegisterTransitCallback(time_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    # Capacity
    def demand_callback(from_index):
        from_node = manager.IndexToNode(from_index)
        return int(data["demands"][from_node])
    demand_cb = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(demand_cb, 0, data["vehicle_capacities"], True, "Capacity")

    # Time windows
    routing.AddDimension(transit_callback_index, 10_000, 10_000, False, "Time")
    time_dimension = routing.GetDimensionOrDie("Time")
    for index in range(routing.Size()):
        if routing.IsEnd(index):
            continue
        node = manager.IndexToNode(index)
        open_t, close_t = data["time_windows"][node]
        time_dimension.CumulVar(index).SetRange(int(open_t), int(close_t))

    depot_open, depot_close = data["time_windows"][data["depot"]]
    for v in range(data["num_vehicles"]):
        time_dimension.CumulVar(routing.Start(v)).SetRange(int(depot_open), int(depot_close))
        time_dimension.CumulVar(routing.End(v)).SetRange(int(depot_open), int(depot_close))

    # Search
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    search_parameters.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    search_parameters.time_limit.FromSeconds(5)

    solution = routing.SolveWithParameters(search_parameters)

    routes_detailed = {}
    routes_simple = {}
    if solution:
        cap_dim = routing.GetDimensionOrDie("Capacity")
        for veh_id in range(data["num_vehicles"]):
            index = routing.Start(veh_id)
            vehicle_path = []
            seq = []
            while not routing.IsEnd(index):
                node = manager.IndexToNode(index)
                time_var = time_dimension.CumulVar(index)
                load_var = cap_dim.CumulVar(index)
                vehicle_path.append({
                    "node": node,
                    "arrival_min": solution.Min(time_var),
                    "load": solution.Value(load_var),
                })
                seq.append(node)
                index = solution.Value(routing.NextVar(index))
            node = manager.IndexToNode(index)
            vehicle_path.append({
                "node": node,
                "arrival_min": solution.Min(time_dimension.CumulVar(index)),
                "load": solution.Value(cap_dim.CumulVar(index)),
            })
            seq.append(node)
            routes_detailed[f"Vehicle {veh_id+1}"] = vehicle_path
            routes_simple[f"Vehicle {veh_id+1}"] = seq

    return data, routes_detailed, routes_simple
