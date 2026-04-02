from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from utils import build_tsp_instance, plot_bar_series

from .common import (
    build_seed_list,
    deep_merge_dict,
    ensure_output_dir,
    evaluate_ga_over_seeds,
    iter_grid_combinations,
    save_json,
    save_rows_as_csv,
)


def _clip_rate(value: float) -> float:
    return float(min(1.0, max(0.0, value)))


def _int_candidates(center: int, delta: int, minimum: int = 1) -> list[int]:
    values = [max(minimum, center - delta), max(minimum, center), max(minimum, center + delta)]
    return sorted(set(int(v) for v in values))


def _float_candidates(center: float, delta: float, clip_rate: bool = False) -> list[float]:
    values = [center - delta, center, center + delta]
    if clip_rate:
        values = [_clip_rate(v) for v in values]
    return sorted(set(round(float(v), 4) for v in values))


def _flatten_row(config: dict[str, Any], summary: dict[str, Any]) -> dict[str, Any]:
    """把单次网格配置与统计结果打平成一行记录。"""
    row: dict[str, Any] = {}
    row.update(config)
    row.update(summary)
    return row


def _rank_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按目标函数排序：先看平均距离，再看平均时间，再看方差。"""
    return sorted(
        rows,
        key=lambda item: (
            float(item["distance_mean"]),
            float(item["time_mean"]),
            float(item["distance_std"]),
        ),
    )


def run_ga_grid_search(
    cities: np.ndarray,
    distance_matrix: np.ndarray,
    base_ga_config: dict[str, Any],
    grid_spec: dict[str, list[Any]],
    seeds: list[int] | None = None,
    output_dir: str | Path = "outputs/ga_grid_search",
    top_k: int = 10,
) -> dict[str, Any]:
    """执行 GA 参数分层网格搜索，并自动给出最优参数组合。"""
    out_dir = ensure_output_dir(output_dir)
    seed_list = build_seed_list(seeds)

    config_rows: list[dict[str, Any]] = []
    raw_run_rows: list[dict[str, Any]] = []

    for grid_values in iter_grid_combinations(grid_spec):
        candidate_config = deep_merge_dict(base_ga_config, grid_values)
        runs, summary = evaluate_ga_over_seeds(
            cities=cities,
            distance_matrix=distance_matrix,
            ga_config=candidate_config,
            seeds=seed_list,
        )

        config_row = _flatten_row(grid_values, summary)
        config_rows.append(config_row)

        for run in runs:
            raw_run_rows.append(
                {
                    **grid_values,
                    "seed": int(run["extra"].get("seed", candidate_config.get("seed", seed_list[0]))),
                    "distance": float(run["distance"]),
                    "time_sec": float(run["time_sec"]),
                    "generations_run": int(run["extra"]["generations_run"]),
                    "convergence_generation": int(run["extra"]["convergence_generation"]),
                    "population_diversity": float(run["extra"].get("population_diversity", float("nan"))),
                    "mutation_method": run["extra"].get("mutation_method", candidate_config.get("mutation_method")),
                }
            )

    ranked_rows = _rank_rows(config_rows)
    best_row = ranked_rows[0] if ranked_rows else {}

    raw_csv = save_rows_as_csv(raw_run_rows, out_dir / "grid_search_runs.csv")
    summary_csv = save_rows_as_csv(ranked_rows, out_dir / "grid_search_summary.csv")
    best_json = save_json(best_row, out_dir / "best_grid_config.json")

    report_lines = [
        "# GA Grid Search Summary",
        "",
        f"Seed list: {seed_list}",
        f"Total combinations: {len(ranked_rows)}",
        "",
        "## Best configuration",
        json_like_text(best_row),
        "",
        "## Top configurations",
    ]
    for index, row in enumerate(ranked_rows[:top_k], start=1):
        report_lines.append(
            f"{index}. distance_mean={row['distance_mean']:.4f}, time_mean={row['time_mean']:.6f}, config={extract_grid_config(row, grid_spec)}"
        )

    report_path = out_dir / "grid_search_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    top_labels = [f"#{index + 1}" for index in range(min(top_k, len(ranked_rows)))]
    top_distances = [float(row["distance_mean"]) for row in ranked_rows[:top_k]]
    top_times = [float(row["time_mean"]) for row in ranked_rows[:top_k]]

    distance_bar = plot_bar_series(
        labels=top_labels,
        values=top_distances,
        title="Top GA Configurations by Mean Distance",
        ylabel="Mean Distance",
        output_dir=str(out_dir),
        filename="top_configs_distance.png",
    )
    time_bar = plot_bar_series(
        labels=top_labels,
        values=top_times,
        title="Top GA Configurations by Mean Runtime",
        ylabel="Mean Runtime (s)",
        output_dir=str(out_dir),
        filename="top_configs_runtime.png",
    )

    return {
        "best_config": best_row,
        "ranked_rows": ranked_rows,
        "raw_csv": raw_csv,
        "summary_csv": summary_csv,
        "best_json": best_json,
        "report_md": str(report_path),
        "plots": {
            "distance_bar": distance_bar,
            "runtime_bar": time_bar,
        },
    }


def run_ga_grid_search_on_random_instance(
    base_ga_config: dict[str, Any],
    grid_spec: dict[str, list[Any]],
    num_cities: int = 30,
    width: float = 100.0,
    height: float = 100.0,
    instance_seed: int | None = 42,
    seeds: list[int] | None = None,
    output_dir: str | Path = "outputs/ga_grid_search",
    top_k: int = 10,
) -> dict[str, Any]:
    """生成随机 TSP 实例后执行 GA 网格搜索。"""
    instance = build_tsp_instance(
        num_cities=num_cities,
        width=width,
        height=height,
        seed=instance_seed,
    )
    search_output = run_ga_grid_search(
        cities=instance["cities"],
        distance_matrix=instance["distance_matrix"],
        base_ga_config=base_ga_config,
        grid_spec=grid_spec,
        seeds=seeds,
        output_dir=output_dir,
        top_k=top_k,
    )
    return {
        "instance": instance,
        "search": search_output,
    }


def run_ga_layered_grid_search(
    cities: np.ndarray,
    distance_matrix: np.ndarray,
    base_ga_config: dict[str, Any],
    coarse_grid_spec: dict[str, list[Any]] | None = None,
    seeds: list[int] | None = None,
    output_dir: str | Path = "outputs/ga_grid_search",
    top_k: int = 10,
) -> dict[str, Any]:
    """执行分层网格搜索：先粗搜，再围绕粗搜最优做细调。"""
    out_dir = ensure_output_dir(output_dir)

    coarse_spec = coarse_grid_spec or {
        "population_size": [50, 80, 120],
        "max_generations": [200, 300],
        "crossover_rate": [0.8, 0.9],
        "mutation_rate": [0.08, 0.12],
        "elite_count": [2, 3],
        "mutation_method": ["inversion", "swap"],
    }

    coarse_output = run_ga_grid_search(
        cities=cities,
        distance_matrix=distance_matrix,
        base_ga_config=base_ga_config,
        grid_spec=coarse_spec,
        seeds=seeds,
        output_dir=out_dir / "coarse",
        top_k=top_k,
    )

    coarse_best = coarse_output.get("best_config", {})
    if not coarse_best:
        return {
            "coarse": coarse_output,
            "fine": {},
            "best_config": {},
        }

    center_population = int(coarse_best.get("population_size", base_ga_config.get("population_size", 80)))
    center_generations = int(coarse_best.get("max_generations", base_ga_config.get("max_generations", 300)))
    center_crossover = float(coarse_best.get("crossover_rate", base_ga_config.get("crossover_rate", 0.85)))
    center_mutation = float(coarse_best.get("mutation_rate", base_ga_config.get("mutation_rate", 0.10)))
    center_elite = int(coarse_best.get("elite_count", base_ga_config.get("elite_count", 3)))
    center_greedy = float(coarse_best.get("greedy_init_ratio", base_ga_config.get("greedy_init_ratio", 0.15)))
    center_no_improve = int(coarse_best.get("no_improve_limit", base_ga_config.get("no_improve_limit", 60)))

    fine_spec = {
        "population_size": _int_candidates(center_population, delta=20, minimum=10),
        "max_generations": _int_candidates(center_generations, delta=80, minimum=20),
        "crossover_rate": _float_candidates(center_crossover, delta=0.05, clip_rate=True),
        "mutation_rate": _float_candidates(center_mutation, delta=0.03, clip_rate=True),
        "elite_count": _int_candidates(center_elite, delta=1, minimum=1),
        "greedy_init_ratio": _float_candidates(center_greedy, delta=0.05, clip_rate=True),
        "no_improve_limit": _int_candidates(center_no_improve, delta=20, minimum=5),
        "tournament_size": [2, 3, 4],
        "mutation_method": [str(coarse_best.get("mutation_method", "inversion"))],
    }

    fine_output = run_ga_grid_search(
        cities=cities,
        distance_matrix=distance_matrix,
        base_ga_config=base_ga_config,
        grid_spec=fine_spec,
        seeds=seeds,
        output_dir=out_dir / "fine",
        top_k=top_k,
    )

    return {
        "coarse": coarse_output,
        "fine": fine_output,
        "best_config": fine_output.get("best_config", {}),
    }


def run_ga_layered_grid_search_on_random_instance(
    base_ga_config: dict[str, Any],
    coarse_grid_spec: dict[str, list[Any]] | None = None,
    num_cities: int = 30,
    width: float = 100.0,
    height: float = 100.0,
    instance_seed: int | None = 42,
    seeds: list[int] | None = None,
    output_dir: str | Path = "outputs/ga_grid_search",
    top_k: int = 10,
) -> dict[str, Any]:
    """生成随机实例后执行分层网格搜索。"""
    instance = build_tsp_instance(
        num_cities=num_cities,
        width=width,
        height=height,
        seed=instance_seed,
    )
    layered_output = run_ga_layered_grid_search(
        cities=instance["cities"],
        distance_matrix=instance["distance_matrix"],
        base_ga_config=base_ga_config,
        coarse_grid_spec=coarse_grid_spec,
        seeds=seeds,
        output_dir=output_dir,
        top_k=top_k,
    )
    return {
        "instance": instance,
        "search": layered_output,
    }


def extract_grid_config(row: dict[str, Any], grid_spec: dict[str, list[Any]]) -> dict[str, Any]:
    """从汇总行中提取网格配置字段，便于报告展示。"""
    return {key: row.get(key) for key in grid_spec.keys()}


def json_like_text(payload: dict[str, Any]) -> str:
    """把字典转成便于写进 Markdown 的简洁文本。"""
    if not payload:
        return "{}"
    lines = ["{"]
    for key, value in payload.items():
        lines.append(f"  {key}: {value}")
    lines.append("}")
    return "\n".join(lines)
