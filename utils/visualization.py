from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _ensure_output_dir(output_dir: str = "outputs") -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    return out


def plot_route(
    cities: np.ndarray,
    tour: list[int],
    title: str = "TSP Route",
    output_dir: str = "outputs",
    filename: str = "route.png",
) -> str:
    """Plot and save a route over city coordinates."""
    out = _ensure_output_dir(output_dir)
    path = out / filename

    route_points = cities[tour]

    plt.figure(figsize=(8, 6))
    plt.scatter(cities[:, 0], cities[:, 1], c="tab:blue", s=30, label="Cities")
    plt.plot(route_points[:, 0], route_points[:, 1], c="tab:red", linewidth=1.5, label="Route")
    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return str(path)


def plot_best_history(
    results: list[dict[str, Any]],
    title: str = "Best Distance History",
    output_dir: str = "outputs",
    filename: str = "best_history.png",
) -> str:
    """Plot and save best-history curves for one or multiple algorithms."""
    out = _ensure_output_dir(output_dir)
    path = out / filename

    plt.figure(figsize=(8, 6))
    for result in results:
        history = result.get("best_history", [])
        label = str(result.get("name", "algorithm"))
        if history:
            plt.plot(range(len(history)), history, linewidth=1.8, label=label)

    plt.title(title)
    plt.xlabel("Iteration / Construction Step")
    plt.ylabel("Best Distance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return str(path)


def plot_runtime_bar(
    results: list[dict[str, Any]],
    title: str = "Algorithm Runtime Comparison",
    output_dir: str = "outputs",
    filename: str = "runtime_bar.png",
) -> str:
    """Plot and save runtime bar chart from result dictionaries."""
    out = _ensure_output_dir(output_dir)
    path = out / filename

    names = [str(r.get("name", "algorithm")) for r in results]
    runtimes = [float(r.get("time_sec", 0.0)) for r in results]

    plt.figure(figsize=(8, 6))
    plt.bar(names, runtimes, color="tab:green")
    plt.title(title)
    plt.xlabel("Algorithm")
    plt.ylabel("Runtime (s)")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return str(path)


def plot_bar_series(
    labels: list[str],
    values: list[float],
    title: str,
    ylabel: str,
    output_dir: str = "outputs",
    filename: str = "bar_series.png",
) -> str:
    """Plot a simple bar chart for a labeled numeric series."""
    out = _ensure_output_dir(output_dir)
    path = out / filename

    plt.figure(figsize=(10, 6))
    plt.bar(labels, values, color="tab:blue")
    plt.title(title)
    plt.xlabel("Label")
    plt.ylabel(ylabel)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return str(path)


def plot_boxplot(
    series_by_label: dict[str, list[float]],
    title: str,
    ylabel: str,
    output_dir: str = "outputs",
    filename: str = "boxplot.png",
) -> str:
    """Plot a boxplot from labeled numeric series.

    适合批量随机种子实验中展示距离、耗时等分布。
    """
    out = _ensure_output_dir(output_dir)
    path = out / filename

    labels = list(series_by_label.keys())
    data = [series_by_label[label] for label in labels]

    plt.figure(figsize=(10, 6))
    plt.boxplot(data, labels=labels, showmeans=True)
    plt.title(title)
    plt.xlabel("Series")
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return str(path)
