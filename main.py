from typing import Any

from algorithms import ALGORITHMS
from experiments.run_advanced_suite import print_advanced_summary, run_advanced_suite
from utils import build_tsp_instance, plot_best_history, plot_route, plot_runtime_bar


EXPERIMENT_CONFIG: dict[str, Any] = {
    "num_cities": 30,
    "width": 100.0,
    "height": 100.0,
    "seed": 42,
    "output_dir": "outputs",
    "algorithms": {
        "greedy_nearest_neighbor": {
            "start_city": 0,
        },
        "genetic_algorithm": {
            "population_size": 80,
            "max_generations": 300,
            "tournament_size": 3,
            "crossover_rate": 0.85,
            "mutation_rate": 0.10,
            "mutation_method": "inversion",
            "elite_count": 3,
            "greedy_init_ratio": 0.15,
            "no_improve_limit": 60,
            "seed": 42,
        },
    },
}

ADVANCED_EXPERIMENTS_CONFIG: dict[str, Any] = {
    "enabled": False,
}


REQUIRED_RESULT_KEYS = {
    "name",
    "tour",
    "distance",
    "time_sec",
    "best_history",
    "extra",
}


def validate_result_schema(result: dict[str, Any]) -> None:
    missing = REQUIRED_RESULT_KEYS.difference(result.keys())
    if missing:
        raise ValueError(f"Algorithm result missing keys: {sorted(missing)}")


def run_experiment(config: dict[str, Any]) -> dict[str, Any]:
    instance = build_tsp_instance(
        num_cities=int(config["num_cities"]),
        width=float(config["width"]),
        height=float(config["height"]),
        seed=int(config["seed"]),
    )

    cities = instance["cities"]
    distance_matrix = instance["distance_matrix"]

    results: list[dict[str, Any]] = []
    for name, algo_cfg in config["algorithms"].items():
        if name not in ALGORITHMS:
            raise ValueError(f"Algorithm not registered: {name}")

        solve_fn = ALGORITHMS[name]
        result = solve_fn(cities=cities, distance_matrix=distance_matrix, config=algo_cfg)
        validate_result_schema(result)
        results.append(result)

    output_dir = str(config["output_dir"])

    route_files = []
    for result in results:
        route_file = plot_route(
            cities=cities,
            tour=result["tour"],
            title=f"Route - {result['name']}",
            output_dir=output_dir,
            filename=f"route_{result['name']}.png",
        )
        route_files.append(route_file)

    best_history_file = plot_best_history(results=results, output_dir=output_dir)
    runtime_file = plot_runtime_bar(results=results, output_dir=output_dir)

    return {
        "instance": instance,
        "results": results,
        "plots": {
            "routes": route_files,
            "best_history": best_history_file,
            "runtime": runtime_file,
        },
    }


def print_summary(experiment_output: dict[str, Any]) -> None:
    meta = experiment_output["instance"]["meta"]
    print("=== TSP Experiment Summary ===")
    print(
        f"Cities: {meta['num_cities']} | Area: {meta['width']} x {meta['height']} | Seed: {meta['seed']}"
    )

    for result in experiment_output["results"]:
        print(
            f"- {result['name']}: distance={result['distance']:.4f}, "
            f"time={result['time_sec']:.6f}s, steps={len(result['best_history'])}"
        )

    print("Plots saved to:")
    for route_path in experiment_output["plots"]["routes"]:
        print(f"  * {route_path}")
    print(f"  * {experiment_output['plots']['best_history']}")
    print(f"  * {experiment_output['plots']['runtime']}")


if __name__ == "__main__":
    output = run_experiment(EXPERIMENT_CONFIG)
    print_summary(output)

    if bool(ADVANCED_EXPERIMENTS_CONFIG.get("enabled", False)):
        advanced_output = run_advanced_suite()
        print_advanced_summary(advanced_output)
