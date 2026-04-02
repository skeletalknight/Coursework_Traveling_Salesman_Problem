from __future__ import annotations

import csv
import json
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from algorithms import ALGORITHMS


GA_ALGORITHM_NAME = "genetic_algorithm"


def ensure_output_dir(output_dir: str | Path) -> Path:
    """创建输出目录，统一管理实验结果文件。"""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def deep_merge_dict(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """对嵌套字典执行递归合并，便于组合实验配置。"""
    merged: dict[str, Any] = dict(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def iter_grid_combinations(grid_spec: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """把网格定义展开成笛卡尔积组合列表。"""
    if not grid_spec:
        return [{}]

    keys = list(grid_spec.keys())
    values = [list(grid_spec[key]) for key in keys]
    combinations = []
    for combo in product(*values):
        combinations.append(dict(zip(keys, combo)))
    return combinations


def json_safe(value: Any) -> Any:
    """把对象转换成适合写入 CSV/JSON 的值。"""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, np.generic):
        return value.item()
    return json.dumps(value, ensure_ascii=False)


def save_rows_as_csv(rows: list[dict[str, Any]], file_path: str | Path) -> str:
    """将字典列表保存为 CSV。"""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        path.write_text("", encoding="utf-8")
        return str(path)

    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json_safe(row.get(key)) for key in fieldnames})
    return str(path)


def save_json(payload: dict[str, Any], file_path: str | Path) -> str:
    """保存 JSON 文件，便于复现实验配置。"""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return str(path)


def summarize_numeric_series(values: list[float]) -> dict[str, float]:
    """计算均值、方差、标准差、最小值和最大值。"""
    if not values:
        return {
            "mean": float("nan"),
            "variance": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }

    array = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(array)),
        "variance": float(np.var(array)),
        "std": float(np.std(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def evaluate_ga_once(cities: np.ndarray, distance_matrix: np.ndarray, ga_config: dict[str, Any]) -> dict[str, Any]:
    """执行一次 GA，并返回标准结果字典。"""
    solve_fn = ALGORITHMS[GA_ALGORITHM_NAME]
    return solve_fn(cities=cities, distance_matrix=distance_matrix, config=ga_config)


def evaluate_ga_over_seeds(
    cities: np.ndarray,
    distance_matrix: np.ndarray,
    ga_config: dict[str, Any],
    seeds: list[int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """在一组随机种子上重复执行 GA，并返回原始结果与汇总统计。"""
    if not seeds:
        raise ValueError("seeds cannot be empty")

    runs: list[dict[str, Any]] = []
    for seed in seeds:
        run_config = dict(ga_config)
        run_config["seed"] = int(seed)
        result = evaluate_ga_once(cities=cities, distance_matrix=distance_matrix, ga_config=run_config)
        runs.append(result)

    distances = [float(result["distance"]) for result in runs]
    runtimes = [float(result["time_sec"]) for result in runs]
    generations = [float(result["extra"]["generations_run"]) for result in runs]
    convergence_generations = [float(result["extra"]["convergence_generation"]) for result in runs]
    diversities = [float(result["extra"].get("population_diversity", float("nan"))) for result in runs]

    distance_stats = summarize_numeric_series(distances)
    runtime_stats = summarize_numeric_series(runtimes)
    generation_stats = summarize_numeric_series(generations)
    convergence_stats = summarize_numeric_series(convergence_generations)
    diversity_stats = summarize_numeric_series(diversities)

    summary = {
        "n_runs": len(runs),
        "distance_mean": distance_stats["mean"],
        "distance_variance": distance_stats["variance"],
        "distance_std": distance_stats["std"],
        "distance_min": distance_stats["min"],
        "distance_max": distance_stats["max"],
        "time_mean": runtime_stats["mean"],
        "time_variance": runtime_stats["variance"],
        "time_std": runtime_stats["std"],
        "time_min": runtime_stats["min"],
        "time_max": runtime_stats["max"],
        "generations_mean": generation_stats["mean"],
        "generations_variance": generation_stats["variance"],
        "generations_std": generation_stats["std"],
        "convergence_generation_mean": convergence_stats["mean"],
        "convergence_generation_variance": convergence_stats["variance"],
        "convergence_generation_std": convergence_stats["std"],
        "population_diversity_mean": diversity_stats["mean"],
        "population_diversity_variance": diversity_stats["variance"],
        "population_diversity_std": diversity_stats["std"],
        "best_seed": int(seeds[int(np.argmin(distances))]),
        "worst_seed": int(seeds[int(np.argmax(distances))]),
        "cv_distance": float(distance_stats["std"] / distance_stats["mean"]) if distance_stats["mean"] else float("nan"),
        "cv_time": float(runtime_stats["std"] / runtime_stats["mean"]) if runtime_stats["mean"] else float("nan"),
    }

    return runs, summary


def build_seed_list(seeds: list[int] | None = None, num_seeds: int = 10, base_seed: int = 42) -> list[int]:
    """生成默认随机种子列表。"""
    if seeds:
        return [int(seed) for seed in seeds]
    return [base_seed + i for i in range(num_seeds)]
