from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from utils import build_tsp_instance, plot_best_history, plot_boxplot

from .common import (
    build_seed_list,
    ensure_output_dir,
    evaluate_ga_over_seeds,
    save_json,
    save_rows_as_csv,
)


def run_ga_seed_sweep(
    cities: np.ndarray,
    distance_matrix: np.ndarray,
    ga_config: dict[str, Any],
    seeds: list[int] | None = None,
    num_seeds: int = 10,
    output_dir: str | Path = "outputs/ga_seed_sweep",
) -> dict[str, Any]:
    """在固定城市集上，对 GA 做批量随机种子实验。"""
    out_dir = ensure_output_dir(output_dir)
    seed_list = build_seed_list(seeds, num_seeds=num_seeds)

    runs, summary = evaluate_ga_over_seeds(
        cities=cities,
        distance_matrix=distance_matrix,
        ga_config=ga_config,
        seeds=seed_list,
    )

    raw_rows: list[dict[str, Any]] = []
    for index, run in enumerate(runs):
        raw_rows.append(
            {
                "seed": int(seed_list[index]),
                "distance": float(run["distance"]),
                "time_sec": float(run["time_sec"]),
                "generations_run": int(run["extra"]["generations_run"]),
                "convergence_generation": int(run["extra"]["convergence_generation"]),
                "population_diversity": float(run["extra"].get("population_diversity", float("nan"))),
                "best_history_length": len(run.get("best_history", [])),
            }
        )

    summary_row = {
        **summary,
        **{f"ga_{key}": value for key, value in ga_config.items()},
        "seed_count": len(seed_list),
    }

    raw_csv = save_rows_as_csv(raw_rows, out_dir / "seed_sweep_runs.csv")
    summary_csv = save_rows_as_csv([summary_row], out_dir / "seed_sweep_summary.csv")
    summary_json = save_json(summary_row, out_dir / "seed_sweep_summary.json")

    histories_plot = plot_best_history(
        results=runs,
        title="GA Best Distance Histories Across Seeds",
        output_dir=str(out_dir),
        filename="seed_sweep_histories.png",
    )
    distance_boxplot = plot_boxplot(
        series_by_label={"distance": [float(run["distance"]) for run in runs]},
        title="GA Distance Distribution Across Seeds",
        ylabel="Distance",
        output_dir=str(out_dir),
        filename="seed_sweep_distance_boxplot.png",
    )
    runtime_boxplot = plot_boxplot(
        series_by_label={"runtime": [float(run["time_sec"]) for run in runs]},
        title="GA Runtime Distribution Across Seeds",
        ylabel="Runtime (s)",
        output_dir=str(out_dir),
        filename="seed_sweep_runtime_boxplot.png",
    )

    report_path = out_dir / "seed_sweep_report.md"
    report_lines = [
        "# GA Seed Sweep Summary",
        "",
        f"Seed list: {seed_list}",
        f"Seed count: {len(seed_list)}",
        "",
        "## Statistics",
        f"- distance_mean: {summary['distance_mean']:.4f}",
        f"- distance_variance: {summary['distance_variance']:.4f}",
        f"- distance_std: {summary['distance_std']:.4f}",
        f"- time_mean: {summary['time_mean']:.6f}",
        f"- time_variance: {summary['time_variance']:.6f}",
        f"- time_std: {summary['time_std']:.6f}",
        f"- generations_mean: {summary['generations_mean']:.4f}",
        f"- convergence_generation_mean: {summary['convergence_generation_mean']:.4f}",
        f"- population_diversity_mean: {summary['population_diversity_mean']:.4f}",
        "",
        "## Best / Worst Seed",
        f"- best_seed: {summary['best_seed']}",
        f"- worst_seed: {summary['worst_seed']}",
        f"- cv_distance: {summary['cv_distance']:.6f}",
        f"- cv_time: {summary['cv_time']:.6f}",
    ]
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    return {
        "seed_list": seed_list,
        "runs": runs,
        "summary": summary_row,
        "raw_csv": raw_csv,
        "summary_csv": summary_csv,
        "summary_json": summary_json,
        "report_md": str(report_path),
        "plots": {
            "histories": histories_plot,
            "distance_boxplot": distance_boxplot,
            "runtime_boxplot": runtime_boxplot,
        },
    }


def run_ga_seed_sweep_on_random_instance(
    ga_config: dict[str, Any],
    seeds: list[int] | None = None,
    num_seeds: int = 10,
    num_cities: int = 30,
    width: float = 100.0,
    height: float = 100.0,
    instance_seed: int | None = 42,
    output_dir: str | Path = "outputs/ga_seed_sweep",
) -> dict[str, Any]:
    """生成随机 TSP 实例后执行批量种子实验。"""
    instance = build_tsp_instance(
        num_cities=num_cities,
        width=width,
        height=height,
        seed=instance_seed,
    )
    sweep_output = run_ga_seed_sweep(
        cities=instance["cities"],
        distance_matrix=instance["distance_matrix"],
        ga_config=ga_config,
        seeds=seeds,
        num_seeds=num_seeds,
        output_dir=output_dir,
    )
    return {
        "instance": instance,
        "sweep": sweep_output,
    }
