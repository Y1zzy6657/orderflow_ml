# orderflow_ml：订单流短期价格预测 + 接入做市

> 状态：需求文档（代码你自己写）。预计 3 周，每周 15h 左右。
> 一句话目标：用 Binance BTCUSDT 永续合约的一档报价和逐笔成交，预测未来 1s / 10s / 60s 的中间价变化，判断这个信号能不能改善 market-making-sim 里的做市（降低逆向选择）。

## 为什么做

- 现有三个项目都是模拟或回测，这个项目补上"高频数据 + 机器学习"这一块。
- 能直接回答做市项目留下的问题：真实成交平均每笔亏约 1.2 bps，原因是被知情交易者挑中（逆向选择）。如果能提前几秒看出价格方向，就能把报价往有利的一边偏。
- 面试能讲的点：严格的时间切分、无前视（no look-ahead）、和简单基准比较、扣费后是否还有效。

## 数据（15 号回国前必须下好，国内访问 Binance 不稳定）

数据来源是 data.binance.vision，官方公开、免费、按日打包。

| 数据 | 路径 | 可用日期 | 单日大小（zip） |
|---|---|---|---|
| 永续一档报价 bookTicker | `data/futures/um/daily/bookTicker/BTCUSDT/` | **2023-05-16 ~ 2024-03-30**（之后不再提供） | 约 50–90 MB |
| 永续逐笔成交 aggTrades | `data/futures/um/daily/aggTrades/BTCUSDT/` | 到现在 | 几十 MB |

建议下载的日期（两段行情不同，用来检验稳健性）：

- 训练/验证：2023-11-01 ~ 2023-11-21（21 天）
- 测试：2024-03-01 ~ 2024-03-14（14 天，大涨行情）

总共约 35 天 × 2 种数据，压缩后 2–4 GB。下载器直接改 `market-making-sim/data/download_binance.py`：加 `--market futures` 和 `--type bookTicker|aggTrades` 两个参数，继续用 .CHECKSUM 校验。原始数据放 `data/cache/`，不进 git。

## 目录结构（建议）

```
orderflow_ml/
  data/download.py        # 下载 + 校验
  data/to_parquet.py      # zip/csv → 每日 parquet
  ofml/features.py        # 特征（只许用 t 及以前的数据）
  ofml/targets.py         # 预测目标
  ofml/models.py          # 基准 + LightGBM
  ofml/backtest_mm.py     # 接入做市的回放
  experiments/f1_...py ~ f5_...py
  tests/
  figures/  results/
```

## 分步任务

### F1 数据管线
要求：
- 下载、校验，每天转一个 parquet。字段统一为：时间戳（ms）、bid_px、bid_qty、ask_px、ask_qty；成交侧为价格、数量、主动方向（由 `is_buyer_maker` 推出）。
- 生成数据质量报告：每天的行数、`update_id` 是否单调、是否出现 bid ≥ ask、最长断档多久。

验收：
- [ ] 35 天数据都有 parquet，校验全部通过
- [ ] 质量报告表（csv）；有问题的天要么剔除，要么写明原因
- [ ] 测试：bid < ask 恒成立；时间戳单调

### F2 特征和目标
采样：按固定时间网格采样，步长 $\Delta = 100\text{ms}$（可改成 1s），每个格点取当时最新的一档报价。

目标：中间价 $m_t = (P^b_t + P^a_t)/2$，未来 $h$ 秒收益（单位 bps）
$$ r_{t,h} = 10^4\left(\frac{m_{t+h}}{m_t} - 1\right),\quad h \in \{1, 10, 60\}\text{ s} $$

核心特征是 OFI（Cont, Kukanov & Stoikov 2014）。每次一档报价更新 $n$ 的贡献为
$$ e_n = \mathbb{1}\{P^b_n \ge P^b_{n-1}\} q^b_n - \mathbb{1}\{P^b_n \le P^b_{n-1}\} q^b_{n-1} - \mathbb{1}\{P^a_n \le P^a_{n-1}\} q^a_n + \mathbb{1}\{P^a_n \ge P^a_{n-1}\} q^a_{n-1} $$
$$ \mathrm{OFI}_{[t-w,\,t]} = \sum_{n:\, t-w < \tau_n \le t} e_n ,\quad w \in \{1, 5, 30\}\text{ s} $$

其他特征（每个都要能讲清楚含义）：
- 队列不平衡 $I_t = \dfrac{q^b_t - q^a_t}{q^b_t + q^a_t}$
- microprice 偏离：$\dfrac{P^a q^b + P^b q^a}{q^b + q^a} - m_t$
- 主动成交净量（买 − 卖），窗口同上
- 价差、过去 $w$ 秒的已实现波动率、成交笔数

验收：
- [ ] **无前视测试**：把 $t$ 之后的数据随便改掉，$t$ 时刻的所有特征不变（必须写成单元测试）
- [ ] 同期回归 $\Delta m_{[t-w,t]} = \beta\,\mathrm{OFI}_{[t-w,t]} + \varepsilon$ 的 $R^2$ 应该明显大于 0（复现论文结论，用来检查 OFI 算对没有）。图：$\Delta m$ 对 OFI 的散点或分箱均值

### F3 基准模型
要求：对每个 $h$，比较
1. 零预测 $\hat r = 0$
2. 只用滞后 OFI 的线性回归
3. 用全部特征的线性回归（Ridge）

切分：按天滚动（walk-forward），用前 $k$ 天训练、下一天测试，测试集绝不参与调参。

指标：样本外 $R^2_{oos} = 1 - \dfrac{\sum (r-\hat r)^2}{\sum r^2}$（以零预测为基准）、方向准确率、IC（$\hat r$ 与 $r$ 的 Spearman 相关）。

验收：
- [ ] 表格：每个 $h$ × 每个模型 × 每天，给出均值 ± 标准误
- [ ] 一段说明：可预测性随 $h$ 怎么变化，为什么（预期是 $h$ 越长越弱）

注意：预测型 $R^2$ 很小（1% 左右）是正常的，不要为了把数字做大去偷看测试集。

### F4 机器学习
要求：
- LightGBM（主要），可选一个小 MLP 做对比；超参数只在验证天上调
- 特征重要性：在验证集上做 permutation importance
- 显著性：对比 LightGBM 和 Ridge 每天的平方误差差值 $d_t$，用 Diebold–Mariano 检验（或配对 t 检验，标准误按 Newey–West 修正）

验收：
- [ ] 测试段（2024-03）上，LightGBM 相对 Ridge 的提升是否显著，写清楚结论；不显著也是结论
- [ ] 训练段和测试段的表现对比：行情变了以后信号还剩多少
- [ ] **成本检查**：把 $|\hat r|$ 的分布和当前 Binance 合约 taker 费率（单位 bps，查官网费率表）画在一张图上。预期结论是：吃单（taker）赚不到钱，只能用在挂单上

### F5 接入做市（这个项目的落点）
在 Avellaneda–Stoikov 的保留价里加入预测信号：
$$ r_t = m_t + \alpha\,\hat r_{t,h}\cdot \frac{m_t}{10^4} - q_t\,\gamma\,\sigma^2 (T-t) $$
$\alpha = 0$ 就是原来的策略。

回放规则沿用 `market-making-sim/experiments/calibrate_real.py`：真实成交价穿过你的报价就算成交。

验收：
- [ ] 测试段上比较 $\alpha = 0$ 和 $\alpha > 0$（$\alpha$ 在验证段选）的：1s/10s/60s markout、扣 maker 费后的 PnL、库存波动
- [ ] markout 的改善要给 bootstrap 置信区间（按天做块 bootstrap）
- [ ] 图：成交后 60 秒内的平均 markout 曲线，两条线对比

### F6 收尾
- [ ] README.md（英文首页）+ README.zh-CN.md，开头三行写清楚结论（数字）
- [ ] `pytest` 全部通过；`requirements.txt`
- [ ] 一张总图：信号 → markout 改善 → PnL
- [ ] 推到 GitHub（Y1zzy6657/orderflow_ml），主页 README 加一行

## 常见的坑
- 时间戳：bookTicker 有 `transaction_time` 和 `event_time`，统一用一个，并在文档里写明
- 采样：最新报价要用前向填充（forward-fill），绝不能后向填充
- 标准化：用训练窗口的统计量，不能用全样本
- 重叠：$h=60\text{s}$ 时相邻样本的目标高度重叠，标准误要做修正（Newey–West 或者降采样）
- 内存：一天的 bookTicker 有几百万行，先降采样到网格上再算特征
