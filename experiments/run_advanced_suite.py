from __future__ import annotations

from typing import Any

from experiments import run_ga_layered_grid_search_on_random_instance, run_ga_seed_sweep
from utils import build_tsp_instance


DEFAULT_INSTANCE_CONFIG: dict[str, Any] = {
    "num_cities": 30,
    "width": 100.0,
    "height": 100.0,
    "seed": 42,
}

DEFAULT_GA_BASE_CONFIG: dict[str, Any] = {
    "population_size": 80,
    "max_generations": 300,
    "tournament_size": 3,
    "crossover_rate": 0.85,
    "mutation_rate": 0.10,
    "mutation_method": "inversion",
    "elite_count": 3,
    "greedy_init_ratio": 0.15,
    "no_improve_limit": 60,
}

DEFAULT_COARSE_GRID_SPEC: dict[str, list[Any]] = {
    "population_size": [50, 80, 120],
    "max_generations": [200, 300],
    "crossover_rate": [0.8, 0.9],
    "mutation_rate": [0.08, 0.12],
    "elite_count": [2, 3],
    "mutation_method": ["inversion", "swap"],
}

DEFAULT_GRID_SEEDS = [101, 202, 303]
DEFAULT_SWEEP_SEEDS = [42 + i for i in range(10)]


def run_advanced_suite() -> dict[str, Any]:
    """执行完整改进实验：分层网格搜索 + 10 次随机种子稳定性实验。"""
    layered = run_ga_layered_grid_search_on_random_instance(
        base_ga_config=DEFAULT_GA_BASE_CONFIG,
        coarse_grid_spec=DEFAULT_COARSE_GRID_SPEC,
        num_cities=DEFAULT_INSTANCE_CONFIG["num_cities"],
        width=DEFAULT_INSTANCE_CONFIG["width"],
        height=DEFAULT_INSTANCE_CONFIG["height"],
        instance_seed=DEFAULT_INSTANCE_CONFIG["seed"],
        seeds=DEFAULT_GRID_SEEDS,
        output_dir="outputs/ga_grid_search",
        top_k=10,
    )

    instance = layered["instance"]
    best_config = layered["search"].get("best_config", {})
    # 从汇总字典中提取真实 GA 参数字段。
    ga_keys = set(DEFAULT_GA_BASE_CONFIG.keys())
    best_ga_config = {
        key: best_config.get(key, DEFAULT_GA_BASE_CONFIG[key]) for key in ga_keys
    }

    seed_sweep = run_ga_seed_sweep(
        cities=instance["cities"],
        distance_matrix=instance["distance_matrix"],
        ga_config=best_ga_config,
        seeds=DEFAULT_SWEEP_SEEDS,
        num_seeds=len(DEFAULT_SWEEP_SEEDS),
        output_dir="outputs/ga_seed_sweep",
    )

    summary = {
        "best_ga_config": best_ga_config,
        "grid_best": best_config,
        "seed_sweep_summary": seed_sweep["summary"],
        "artifacts": {
            "grid": layered["search"],
            "seed_sweep": {
                "raw_csv": seed_sweep["raw_csv"],
                "summary_csv": seed_sweep["summary_csv"],
                "summary_json": seed_sweep["summary_json"],
                "report_md": seed_sweep["report_md"],
                "plots": seed_sweep["plots"],
            },
        },
    }
    return summary


def print_advanced_summary(summary: dict[str, Any]) -> None:
    print("=== Advanced GA Experiment Summary ===")
    print("Best GA config from layered grid search:")
    for key, value in summary["best_ga_config"].items():
        print(f"- {key}: {value}")

    sweep = summary["seed_sweep_summary"]
    print("\nSeed sweep statistics (10 runs):")
    print(f"- distance_mean: {sweep['distance_mean']:.4f}")
    print(f"- distance_variance: {sweep['distance_variance']:.4f}")
    print(f"- distance_std: {sweep['distance_std']:.4f}")
    print(f"- time_mean: {sweep['time_mean']:.6f}")
    print(f"- time_variance: {sweep['time_variance']:.6f}")
    print(f"- time_std: {sweep['time_std']:.6f}")


if __name__ == "__main__":
    output = run_advanced_suite()
    print_advanced_summary(output)
