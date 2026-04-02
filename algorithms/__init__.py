from .greedy_nearest_neighbor import solve_tsp as solve_greedy_nearest_neighbor
from .genetic_algorithm import solve_tsp as solve_genetic_algorithm

ALGORITHMS = {
    "greedy_nearest_neighbor": solve_greedy_nearest_neighbor,
    "genetic_algorithm": solve_genetic_algorithm,
}
