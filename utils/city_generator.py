from typing import Any

import numpy as np


def generate_cities(
    num_cities: int = 30,
    width: float = 100.0,
    height: float = 100.0,
    seed: int | None = 42,
) -> np.ndarray:
    """Generate random city coordinates in a 2D rectangle.

    Returns an array of shape (num_cities, 2).
    """
    if num_cities <= 1:
        raise ValueError("num_cities must be greater than 1")
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")

    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, width, size=num_cities)
    y = rng.uniform(0.0, height, size=num_cities)
    return np.column_stack((x, y)).astype(float)


def compute_distance_matrix(cities: np.ndarray) -> np.ndarray:
    """Compute Euclidean distance matrix from city coordinates."""
    if cities.ndim != 2 or cities.shape[1] != 2:
        raise ValueError("cities must have shape (n, 2)")

    diff = cities[:, None, :] - cities[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2), dtype=float)


def build_tsp_instance(
    num_cities: int = 30,
    width: float = 100.0,
    height: float = 100.0,
    seed: int | None = 42,
) -> dict[str, Any]:
    """Build a complete TSP instance with cities and pairwise distances."""
    cities = generate_cities(num_cities=num_cities, width=width, height=height, seed=seed)
    distance_matrix = compute_distance_matrix(cities)
    return {
        "cities": cities,
        "distance_matrix": distance_matrix,
        "meta": {
            "num_cities": num_cities,
            "width": width,
            "height": height,
            "seed": seed,
        },
    }
