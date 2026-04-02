# TSP Lab 01

一个用于旅行商问题（TSP）实验的模块化 Python 项目，强调手写算法实现与可视化对比。

## 项目特点

- 不使用 TSP 专用求解库，核心算法手写实现。
- 统一算法接口，便于新增算法并做公平对比。
- 内置可视化输出：路径图、历史曲线、耗时对比。

## 项目结构

- `main.py`：主流程入口（生成数据、运行算法、输出结果）
- `algorithms/`：算法模块（当前含贪婪与遗传算法）
- `utils/`：城市生成与可视化工具
- `experiments/`：参数网格搜索与随机种子实验
- `doc/`：详细算法与调参文档
- `outputs/`：运行后生成的图像结果

## 运行方式

在 conda 环境中执行：

```bash
conda activate mining
python main.py
```

运行完成后，结果图会保存在 `outputs/` 目录。

## 高级实验（参数搜索与种子统计）

可直接执行：

```bash
conda activate mining
python experiments/run_advanced_suite.py
```

将自动完成：
- GA 分层网格搜索，并输出最优参数组合
- 10 次随机种子实验，并输出均值/方差等统计

结果默认输出到：
- `outputs/ga_grid_search/`
- `outputs/ga_seed_sweep/`

## 算法接口约定

每个算法模块应提供统一入口：

```python
solve_tsp(cities, distance_matrix, config) -> dict
```

返回结果至少包含以下字段：
- `name`：算法名
- `tour`：闭环路径（首尾同城）
- `distance`：总路径长度
- `time_sec`：运行时间
- `best_history`：历史最优值序列
- `extra`：扩展信息

## 详细文档

- `doc/ga_design.md`：遗传算法设计说明
- `doc/ga_parameters.md`：参数解释与调优建议
- `doc/ga_usage.md`：运行与结果解读
