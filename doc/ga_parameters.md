# 遗传算法参数与调优建议

## 1. 默认参数（30 城市）

- population_size: 80
- max_generations: 300
- tournament_size: 3
- crossover_rate: 0.85
- mutation_rate: 0.10
- mutation_method: inversion（可切换 swap）
- elite_count: 3
- greedy_init_ratio: 0.15
- no_improve_limit: 60
- seed: 42

## 2. 参数作用说明

- population_size：更大通常更稳，但耗时上升。
- max_generations：允许更充分搜索，但存在边际收益。
- crossover_rate：过低会减弱重组能力，过高可能导致早熟。
- mutation_rate：过低易陷入局部最优，过高会破坏优秀结构。
- elite_count：过小易退化，过大易降低多样性。
- greedy_init_ratio：可提升初始质量，但过高会降低种群探索性。

## 3. 调参建议

### 情况 A：收敛过早，结果一般

可尝试：
- 提高 mutation_rate（如 0.10 -> 0.15）
- 降低 elite_count（如 3 -> 2）
- 将 mutation_method 改为 swap 进行对比

### 情况 B：收敛很慢，耗时偏高

可尝试：
- 降低 population_size（如 80 -> 60）
- 减小 max_generations（如 300 -> 200）
- 减小 no_improve_limit（如 60 -> 40）

### 情况 C：结果波动大

可尝试：
- 固定 seed 进行可复现实验
- 增加 population_size（如 80 -> 100）
- 增加重复实验次数取均值/方差

## 4. 推荐调参范围（30 城市）

- population_size: 50 ~ 120
- max_generations: 200 ~ 500
- tournament_size: 2 ~ 5
- crossover_rate: 0.75 ~ 0.95
- mutation_rate: 0.05 ~ 0.20
- elite_count: 2 ~ 5
- greedy_init_ratio: 0.10 ~ 0.20
- no_improve_limit: 30 ~ 100
