# 遗传算法使用说明

## 1. 启用方式

遗传算法已通过注册表接入主程序。

在 `main.py` 的 `EXPERIMENT_CONFIG["algorithms"]` 中配置：

```python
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
}
```

## 2. 运行

```bash
conda activate mining
python main.py
```

## 3. 输出解读

控制台会输出每个算法的：
- distance：最终路径长度（越小越好）
- time_sec：运行耗时（秒）
- steps：history 长度（GA 对应代数）

图像输出在 `outputs/`：
- `route_*.png`：每个算法的最终路径
- `best_history.png`：算法历史最优曲线对比
- `runtime_bar.png`：算法耗时柱状图

## 4. 常见问题

1) best_history 为何不是严格下降？
- 如果记录的是“每代最优”，可能会波动。
- 当前实现记录“截至该代全局最优”，应单调不增。

2) 为何 GA 耗时明显高于贪婪？
- GA 属于群体迭代搜索，计算量更大；这是正常现象。

3) 如何切换变异方式？
- 将 `mutation_method` 在 `inversion` 与 `swap` 之间切换即可。
