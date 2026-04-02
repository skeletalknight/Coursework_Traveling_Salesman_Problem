import time
from typing import Any

import numpy as np


def solve_tsp(
    cities: np.ndarray,
    distance_matrix: np.ndarray,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Solve TSP using nearest-neighbor greedy construction.

    Communication contract:
    - Inputs:
      - cities: (n, 2) city coordinates
      - distance_matrix: (n, n) pairwise distances
      - config: optional algorithm settings
    - Output keys:
      - name, tour, distance, time_sec, best_history, extra
    """
    cfg = config or {}

    n_cities = int(cities.shape[0])
    if n_cities == 0:
        raise ValueError("cities cannot be empty")

    start_city = int(cfg.get("start_city", 0)) % n_cities

    t0 = time.perf_counter()

    visited = np.zeros(n_cities, dtype=bool)
    visited[start_city] = True

    tour = [start_city]
    current = start_city

    running_distance = 0.0
    best_history: list[float] = [running_distance]

    for _ in range(n_cities - 1):
        candidates = np.where(~visited)[0]
        nearest_idx = int(np.argmin(distance_matrix[current, candidates]))
        next_city = int(candidates[nearest_idx])

        running_distance += float(distance_matrix[current, next_city])
        best_history.append(running_distance)

        visited[next_city] = True
        tour.append(next_city)
        current = next_city

    running_distance += float(distance_matrix[current, start_city])
    tour.append(start_city)
    best_history.append(running_distance)

    time_sec = time.perf_counter() - t0

    return {
        "name": "greedy_nearest_neighbor",
        "tour": tour,
        "distance": running_distance,
        "time_sec": time_sec,
        "best_history": best_history,
        "extra": {
            "start_city": start_city,
            "n_cities": n_cities,
        },
    }
