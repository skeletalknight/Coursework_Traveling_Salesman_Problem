import time
from typing import Any

import numpy as np


def _compute_tour_distance(tour: np.ndarray, distance_matrix: np.ndarray) -> float:
    """计算一条非闭环路径的总长度，并自动补上回到起点的边。"""
    path_distance = 0.0
    n = int(tour.shape[0])
    for i in range(n - 1):
        path_distance += float(distance_matrix[tour[i], tour[i + 1]])
    path_distance += float(distance_matrix[tour[-1], tour[0]])
    return path_distance


def _nearest_neighbor_tour(start_city: int, distance_matrix: np.ndarray) -> np.ndarray:
    """用于初始化种群的贪婪路径：从给定起点逐步选择最近未访问城市。"""
    n_cities = int(distance_matrix.shape[0])
    visited = np.zeros(n_cities, dtype=bool)
    visited[start_city] = True

    tour = [start_city]
    current = start_city

    for _ in range(n_cities - 1):
        candidates = np.where(~visited)[0]
        nearest_idx = int(np.argmin(distance_matrix[current, candidates]))
        next_city = int(candidates[nearest_idx])
        tour.append(next_city)
        visited[next_city] = True
        current = next_city

    return np.array(tour, dtype=int)


def _initialize_population(
    pop_size: int,
    n_cities: int,
    distance_matrix: np.ndarray,
    greedy_ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """混合初始化：一部分贪婪个体 + 一部分随机排列个体。"""
    if pop_size < 2:
        raise ValueError("population_size must be at least 2")

    greedy_count = int(round(pop_size * greedy_ratio))
    greedy_count = max(0, min(greedy_count, pop_size))

    population = []

    # 贪婪个体：通过不同起点生成，增强初始质量。
    for i in range(greedy_count):
        start_city = int(i % n_cities)
        population.append(_nearest_neighbor_tour(start_city=start_city, distance_matrix=distance_matrix))

    # 随机个体：保证初始多样性。
    for _ in range(pop_size - greedy_count):
        population.append(rng.permutation(n_cities).astype(int))

    return np.array(population, dtype=int)


def _evaluate_population(population: np.ndarray, distance_matrix: np.ndarray) -> np.ndarray:
    """计算种群每个个体的路径长度（越小越好）。"""
    fitness = np.empty(population.shape[0], dtype=float)
    for i, individual in enumerate(population):
        fitness[i] = _compute_tour_distance(individual, distance_matrix)
    return fitness


def _tournament_select_index(
    fitness: np.ndarray,
    tournament_size: int,
    rng: np.random.Generator,
) -> int:
    """锦标赛选择：随机抽样后返回距离最短的个体索引。"""
    n = int(fitness.shape[0])
    size = max(2, min(tournament_size, n))
    candidates = rng.choice(n, size=size, replace=False)
    winner_local = int(np.argmin(fitness[candidates]))
    return int(candidates[winner_local])


def _order_crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """OX 交叉：保留父代片段，再按另一父代顺序填充剩余位置。"""
    n = int(parent1.shape[0])
    cut1, cut2 = sorted(rng.choice(n, size=2, replace=False).tolist())

    def build_child(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        child = np.full(n, -1, dtype=int)
        child[cut1:cut2] = a[cut1:cut2]

        fill_values = [city for city in b if city not in child]
        fill_positions = [idx for idx in range(n) if child[idx] == -1]

        for pos, city in zip(fill_positions, fill_values):
            child[pos] = city
        return child

    return build_child(parent1, parent2), build_child(parent2, parent1)


def _mutate_swap(individual: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """交换变异：随机交换路径中的两个城市位置。"""
    child = individual.copy()
    i, j = sorted(rng.choice(child.shape[0], size=2, replace=False).tolist())
    child[i], child[j] = child[j], child[i]
    return child


def _mutate_inversion(individual: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """反转变异：随机选取一段区间并反转，常用于路径优化。"""
    child = individual.copy()
    i, j = sorted(rng.choice(child.shape[0], size=2, replace=False).tolist())
    child[i : j + 1] = child[i : j + 1][::-1]
    return child


def _mutate(
    individual: np.ndarray,
    mutation_method: str,
    mutation_rate: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """按概率触发变异，并支持 swap / inversion 两种方式。"""
    if rng.random() >= mutation_rate:
        return individual.copy()

    if mutation_method == "swap":
        return _mutate_swap(individual, rng)
    return _mutate_inversion(individual, rng)


def _population_diversity(population: np.ndarray) -> float:
    """计算最终种群的去重比例，作为简洁多样性指标。"""
    unique = {tuple(ind.tolist()) for ind in population}
    return len(unique) / float(population.shape[0])


def solve_tsp(
    cities: np.ndarray,
    distance_matrix: np.ndarray,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """手写遗传算法求解 TSP。

    返回格式严格兼容主程序约定：
    name, tour, distance, time_sec, best_history, extra
    """
    if cities.ndim != 2 or cities.shape[1] != 2:
        raise ValueError("cities must have shape (n, 2)")

    n_cities = int(cities.shape[0])
    if n_cities < 3:
        raise ValueError("genetic algorithm requires at least 3 cities")

    cfg = config or {}
    population_size = int(cfg.get("population_size", 80))
    max_generations = int(cfg.get("max_generations", 300))
    tournament_size = int(cfg.get("tournament_size", 3))
    crossover_rate = float(cfg.get("crossover_rate", 0.85))
    mutation_rate = float(cfg.get("mutation_rate", 0.10))
    mutation_method = str(cfg.get("mutation_method", "inversion")).lower()
    elite_count = int(cfg.get("elite_count", 3))
    greedy_init_ratio = float(cfg.get("greedy_init_ratio", 0.15))
    no_improve_limit = int(cfg.get("no_improve_limit", 60))
    seed = cfg.get("seed", None)

    if mutation_method not in {"inversion", "swap"}:
        raise ValueError("mutation_method must be 'inversion' or 'swap'")
    if not 0.0 <= crossover_rate <= 1.0:
        raise ValueError("crossover_rate must be in [0, 1]")
    if not 0.0 <= mutation_rate <= 1.0:
        raise ValueError("mutation_rate must be in [0, 1]")
    if population_size < 4:
        raise ValueError("population_size must be at least 4")
    if max_generations < 1:
        raise ValueError("max_generations must be at least 1")

    elite_count = max(1, min(elite_count, population_size - 1))

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    population = _initialize_population(
        pop_size=population_size,
        n_cities=n_cities,
        distance_matrix=distance_matrix,
        greedy_ratio=greedy_init_ratio,
        rng=rng,
    )

    best_history: list[float] = []
    global_best_distance = float("inf")
    global_best_tour = population[0].copy()
    convergence_generation = 0
    no_improve_counter = 0

    for gen in range(max_generations):
        fitness = _evaluate_population(population, distance_matrix)
        rank = np.argsort(fitness)

        gen_best_idx = int(rank[0])
        gen_best_distance = float(fitness[gen_best_idx])

        # best_history 记录“截至当前代的全局最优”，保证单调不增。
        if gen_best_distance < global_best_distance:
            global_best_distance = gen_best_distance
            global_best_tour = population[gen_best_idx].copy()
            convergence_generation = gen
            no_improve_counter = 0
        else:
            no_improve_counter += 1

        best_history.append(global_best_distance)

        if no_improve_counter >= no_improve_limit:
            break

        elites = population[rank[:elite_count]].copy()

        offspring = []
        target_offspring_count = population_size - elite_count

        while len(offspring) < target_offspring_count:
            p1_idx = _tournament_select_index(fitness, tournament_size, rng)
            p2_idx = _tournament_select_index(fitness, tournament_size, rng)

            parent1 = population[p1_idx]
            parent2 = population[p2_idx]

            if rng.random() < crossover_rate:
                child1, child2 = _order_crossover(parent1, parent2, rng)
            else:
                child1, child2 = parent1.copy(), parent2.copy()

            child1 = _mutate(child1, mutation_method, mutation_rate, rng)
            child2 = _mutate(child2, mutation_method, mutation_rate, rng)

            offspring.append(child1)
            if len(offspring) < target_offspring_count:
                offspring.append(child2)

        population = np.vstack([elites, np.array(offspring, dtype=int)])

    elapsed = time.perf_counter() - t0

    closed_tour = global_best_tour.tolist() + [int(global_best_tour[0])]

    return {
        "name": "genetic_algorithm",
        "tour": [int(x) for x in closed_tour],
        "distance": float(global_best_distance),
        "time_sec": float(elapsed),
        "best_history": [float(x) for x in best_history],
        "extra": {
            "population_size": population_size,
            "max_generations": max_generations,
            "generations_run": len(best_history),
            "convergence_generation": int(convergence_generation),
            "mutation_method": mutation_method,
            "crossover_rate": crossover_rate,
            "mutation_rate": mutation_rate,
            "elite_count": elite_count,
            "tournament_size": tournament_size,
            "greedy_init_ratio": greedy_init_ratio,
            "no_improve_limit": no_improve_limit,
            "seed": seed,
            "population_diversity": float(_population_diversity(population)),
        },
    }
