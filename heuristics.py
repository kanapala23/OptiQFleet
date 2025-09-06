
import numpy as np
from typing import List, Dict

def nearest_neighbor_route(distance_matrix, start_idx=0, nodes=None):
    n = distance_matrix.shape[0]
    unvisited = set(range(n))
    if nodes is None:
        nodes = list(range(n))
    path = [start_idx]
    unvisited.remove(start_idx)
    current = start_idx
    while unvisited:
        nxt = min(unvisited, key=lambda j: distance_matrix[current, j] if j in nodes else np.inf)
        path.append(nxt)
        unvisited.remove(nxt)
        current = nxt
    path.append(start_idx)
    return path
