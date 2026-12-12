# orderflow_ml：用订单流预测短期价格，并接入做市

**信号。** 在 14 个没见过的测试日（BTCUSDT 永续，2024 年 3 月）上，一档报价和成交流特征对未来中间价变化的样本外 $R^2$ 为：**1 秒 6.1%**（LightGBM）、**10 秒 1.7%**、**60 秒 0.3%**（Ridge），基准是零预测。

**吃单赚不到钱。** 1–10 秒的预测值最大只有 1–2 bps，而吃单一买一卖的手续费是 10 bps；按预测方向吃单，每笔毛利不到 0.7 bps。

**用来偏移挂单有效，但不够。** 把 Avellaneda–Stoikov 的保留价按 10 秒预测值平移后，成交后 10 秒的 markout 从 **−0.74 改善到 −0.58 bps/笔**（+0.16，95% 区间 +0.11 ~ +0.23），扣费前每小时 PnL 改善 **+78 bps × 单位**（区间 +47 ~ +111）；但回放出来的策略仍然亏钱：扣费前每小时 −280，扣 2 bps maker 费后 −1,229。

English: [README.md](README.md)

![summary](figures/summary.png)

以上数字全部来自测试段 2024-03-01 ~ 2024-03-14。所有模型、超参数和偏移强度 $\alpha$ 都只用 2023 年 11 月的数据选定。

## 这个项目做了什么

1. 从 Binance 公开数据站下载 BTCUSDT 永续合约的一档报价（`bookTicker`）和逐笔成交（`aggTrades`），每个文件用官方 SHA-256 校验，再转成每天一个 parquet：35 天，5.73 亿条报价更新，5439 万笔成交。
2. 在 1 秒格点上构造 18 个特征，每个特征只用格点时刻及以前的数据；目标是未来 1、10、60 秒的中间价收益。
3. 比较零预测、只用 OFI 的线性回归、全部特征的 Ridge、LightGBM，按天滚动评估。
4. 把预测接入我之前的项目 [market-making-sim](https://github.com/Y1zzy6657/market-making-sim) 的做市回放。那个项目的结论是：在真实数据上每笔成交因为逆向选择平均亏约 1.2 bps。这里要回答的是：提前几秒知道方向，能不能把这部分亏损降下来。

## 数据

| | data.binance.vision 上的路径 | 天数 | 行数 |
|---|---|---|---|
| 一档报价 | `data/futures/um/daily/bookTicker/BTCUSDT/` | 35 | 572,913,311 |
| 逐笔成交 | `data/futures/um/daily/aggTrades/BTCUSDT/` | 35 | 54,386,354 |

- 训练/验证段：2023-11-01 ~ 2023-11-21（21 天）。测试段：2024-03-01 ~ 2024-03-14（14 天，大涨行情，波动率约为前者的 1.5 倍）。
- 永续合约的 `bookTicker` 归档只有 2023-05-16 ~ 2024-03-30。
- 70 个 zip 共 6.83 GB，不在仓库里；`data/download.py` 负责下载和校验。
- 时间戳：两张表统一用撮合引擎时间（报价的 `transaction_time`、成交的 `transact_time`），单位是 Unix 毫秒。报价文件里的 `event_time` 丢弃。

数据质量报告（[results/data_quality.csv](results/data_quality.csv)）发现两个问题，都做了明确处理：

| 日期 | 问题 | 处理 |
|---|---|---|
| 2023-11-21 | 原始报价文件把当天的两段数据交错写在一起，1137 万行顺序错乱 | 读取时按 `update_id` 排序；排序后时间戳不再倒退，也没有重复的 id |
| 2024-03-08 | 报价从 16:03:07 UTC 起中断 66 分钟，成交没有中断 | 窗口 $[t-30\text{s},\ t+60\text{s}]$ 碰到超过 10 秒的报价中断的格点标为无效；回放时排除 3 个小时的 episode |

其余都干净：没有 bid ≥ ask 的行，没有价格或数量 ≤ 0 的行，35 天的成交 id 全部连续；除了报价中断那天，每天都有 99% 以上的成交方向与当时的盘口一致。

## 特征和目标

格点步长 $\Delta = 1\text{s}$。目标是中间价收益（bps）：$r_{t,h} = 10^4\,(m_{t+h}/m_t - 1)$，$h \in \{1, 10, 60\}$ 秒。

| 特征 | 窗口 | 含义 |
|---|---|---|
| `ofi` | 1、5、30 秒 | 订单流不平衡（Cont, Kukanov & Stoikov 2014）：买一侧净增加的量减去卖一侧净增加的量 |
| `tfi` | 1、5、30 秒 | 主动成交净量：主动买减主动卖 |
| `ntr` | 1、5、30 秒 | 成交笔数 |
| `rv` | 1、5、30 秒 | 中间价的已实现波动率 |
| `ret` | 1、5、30 秒 | 过去的中间价收益 |
| `imb` | 当前 | 队列不平衡 $(q^b - q^a)/(q^b + q^a)$ |
| `mpd` | 当前 | microprice 减中间价（bps） |
| `spread` | 当前 | 买卖价差（bps） |

**无前视**是用单元测试保证的：把时刻 $t$ 之后的全部报价和成交换成随机数，或者直接删掉，$t$ 及以前的所有特征逐位相同（[tests/test_features.py](tests/test_features.py)、[tests/test_dataset.py](tests/test_dataset.py)）。按天滚动的切分和做市回放也各有同类测试。

**OFI 正确性检查。** 同期回归 $\Delta m_{[t-w,t]} = \beta\,\mathrm{OFI}_{[t-w,t]} + \varepsilon$ 在 2023 年 11 月上每天的 $R^2$ 均值为 0.37（1 秒）、0.43（5 秒）、0.44（30 秒），复现了论文的结论：价格变化和 OFI 近似成线性。

![ofi](figures/f2_ofi_contemporaneous.png)

## 预测结果

做法：用前 7 天训练，预测下一天，逐天向前滚动。训练窗口（$k = 7$ 天）、Ridge 的惩罚系数、LightGBM 的规模都只在 2023-11-08 ~ 11-21 上选。表里每个数是"每天一个值"的均值 ± 标准误。

样本外 $R^2$（以零预测为基准，%）：

| $h$ | 模型 | 验证段 2023-11 | **测试段 2024-03** | 测试段，冻结的 11 月模型 |
|---|---|---|---|---|
| 1 秒 | 只用 OFI | 2.00 ± 0.18 | 1.77 ± 0.25 | |
| 1 秒 | Ridge | 4.24 ± 0.34 | 4.34 ± 0.72 | 4.55 ± 0.59 |
| 1 秒 | LightGBM | 6.03 ± 0.44 | **6.09 ± 0.70** | 5.83 ± 0.69 |
| 10 秒 | 只用 OFI | 1.07 ± 0.19 | 0.66 ± 0.15 | |
| 10 秒 | Ridge | 2.66 ± 0.46 | **1.70 ± 0.41** | 1.67 ± 0.40 |
| 10 秒 | LightGBM | 2.81 ± 0.51 | 1.78 ± 0.43 | 1.44 ± 0.37 |
| 60 秒 | 只用 OFI | 0.17 ± 0.03 | 0.10 ± 0.04 | |
| 60 秒 | Ridge | 0.46 ± 0.09 | **0.31 ± 0.10** | 0.37 ± 0.11 |
| 60 秒 | LightGBM | 0.10 ± 0.27 | −0.60 ± 0.23 | −0.94 ± 0.22 |

测试段上 Ridge 的 IC（预测值与实际收益的秩相关）为 0.37、0.17、0.07（1、10、60 秒）；在中间价确实动了的那些秒里，方向预测对的比例是 74%、58%、53%。

这张表说明：

- **可预测性随 $h$ 变长而减弱**，从 1 秒的 6% 降到 60 秒的 0.3%。盘口里的信息只关乎接下来的几笔成交；过了一分钟，它就被新到的信息淹没了。
- **行情变了，信号还在。** 1 秒的测试段 $R^2$ 和验证段持平；10 秒的从 2.7% 降到 1.7%。只用 11 月训练一次、之后三个多月不更新的 Ridge，在 3 月的表现和每天重训的一样好；LightGBM 略差一点（1 秒时 5.8% 对 6.1%）。
- **LightGBM 对 Ridge**（测试段，对每天的 MSE 之差做 Diebold–Mariano 检验，方差用 Newey–West 估计）：

| $h$ | $\Delta R^2$（LightGBM − Ridge，百分点） | DM 检验 $p$ 值 | LightGBM 更好的天数 | 结论 |
|---|---|---|---|---|
| 1 秒 | +1.75 ± 0.50 | 0.001 | 14 / 14 | 显著更好 |
| 10 秒 | +0.07 ± 0.04 | 0.41 | 9 / 14 | 没有显著差别 |
| 60 秒 | −0.92 ± 0.22 | 0.0005 | 2 / 14 | 显著更差 |

- **信号来自哪里。** 验证段上的 permutation importance 显示，1 秒和 10 秒时队列不平衡遥遥领先，其次是 microprice 偏离和 1 秒 OFI。1 秒的方向准确率之所以高，主要是因为很薄的一侧队列即将被吃掉时，中间价会移动半个价位。

![importance](figures/f4_importance.png)

### 成本检查：能不能靠吃单赚钱？

不能。测试段上 $|\hat r|$ 的最大值是 1.3 bps（1 秒）、2.1 bps（10 秒）、6.7 bps（60 秒）。Binance USDⓈ-M 合约普通用户的 taker 费率是单边 5 bps，一买一卖 10 bps。当 $|\hat r| > 0.5$ bps 时按预测方向吃单，每笔扣费前只赚 +0.61 bps（1 秒）、+0.64 bps（10 秒）、+0.19 bps（60 秒）。这个信号只能用在"挂单挂在哪里"上。

![cost](figures/f4_cost_check.png)

## 把信号接入做市

在 Avellaneda–Stoikov 的保留价里加一项：

$$ r_t = m_t + \alpha\,\hat r_{t,h}\,\frac{m_t}{10^4} - q_t\,\gamma\,\sigma^2\,(T - t) $$

$\alpha = 0$ 就是原来的策略。每秒重新报价一次。成交规则沿用 market-making-sim：真实的主动单成交价到达或越过挂单价，就算成交。只挂单不吃单，每笔 1 个单位，每小时结束时按中间价平掉库存。$\sigma$ 和 $k$ 用前一天的数据估计。$\gamma$ 固定为 $10^{-3}$，不调。模型、$h$ 和 $\alpha$ 在验证段上按"扣 maker 费后的 PnL"选择，选中的是 Ridge、$h = 10$ 秒、$\alpha = 1$。

测试段，333 个 1 小时 episode；差值按 episode 配对，置信区间用按天的块自助法：

| | $\alpha = 0$ | $\alpha = 1$ | 差值（95% 区间） |
|---|---|---|---|
| 成交后 1 秒的 markout（bps/笔） | −0.667 | −0.542 | +0.125（+0.092 ~ +0.163） |
| 成交后 10 秒的 markout | −0.740 | −0.578 | **+0.162（+0.110 ~ +0.227）** |
| 成交后 60 秒的 markout | −0.726 | −0.583 | +0.143（+0.095 ~ +0.204） |
| 扣费前 PnL（bps × 单位 / 小时） | −357.7 | −280.2 | **+77.5（+46.8 ~ +111.3）** |
| 扣 2 bps maker 费后的 PnL | −1,315.8 | −1,229.3 | +86.5（+61.3 ~ +115.0） |
| 每小时成交笔数 | 479 | 475 | −4.5（−10.9 ~ +2.8） |
| 库存的均方根（单位） | 0.88 | 0.71 | |
| 每小时 PnL 的标准差（扣费前） | 441 | 387 | |

![markout](figures/f5_markout_curve.png)

信号起到了预期的作用：平均每笔成交之后的不利变动变小了，库存更小，PnL 更高、波动也更小。但它只补上了逆向选择缺口的 22%，策略扣不扣费都是亏的。

### 稳健性，以及结论薄弱的地方

| 测试段上的设定 | 10 秒 markout：$\alpha = 1$ 减 $\alpha = 0$ | 扣费前每小时 PnL 的差值 |
|---|---|---|
| 主设定：碰到即成交，$\gamma = 10^{-3}$ | +0.162（+0.110 ~ +0.227） | +77.5（+46.8 ~ +111.3） |
| 成交价必须越过挂单价才算成交 | −0.017（−0.026 ~ −0.007） | +31.8（+20.3 ~ +44.5） |
| $\gamma = 3 \times 10^{-4}$ | +0.131（+0.085 ~ +0.198） | +92.2（+68.2 ~ +117.0） |
| $\gamma = 3 \times 10^{-3}$ | +0.113（+0.064 ~ +0.176） | +31.4（+14.4 ~ +51.2） |

- **markout 的改善依赖成交规则。** 如果要求成交价严格越过挂单价才算成交，每笔 markout 就不再改善。PnL 仍然改善，原因是偏移后的挂单被成交的次数少了 9%。真实情况介于两种规则之间，取决于排队位置，而一档数据看不到排队位置。
- **更大的 $\alpha$ 在扣费前看起来更好，但我不信这个数。** 测试段上 $\alpha = 4$ 能把扣费前的 PnL 拉到每小时 −61，成交笔数翻倍（每小时 929 笔对 479 笔）。成交越多，越依赖上面那个偏乐观的成交假设；这部分改善在真实排队下还能剩多少，我没有测。扣费后它是最差的一档。这一档没有被选中，只是列出来供参考（[results/f5_robustness.csv](results/f5_robustness.csv)）。

## 局限

- **成交假设偏乐观。** 回放假设我的单子排在该价位的队首、没有市场冲击、每小时按中间价免费平仓。
- **没有延迟。** 特征用的是交易所时间戳。真实系统看到每条更新要晚几毫秒，而 1 秒信号主要来自队列不平衡，它衰减得最快。
- **只有一个品种、35 天。** 测试段是一段 14 天的单边上涨。标准误是 14 天之间的。
- **费率。** 用的是 Binance 帮助文档里普通用户的费率：maker 2 bps、taker 5 bps。2026-12-11 查阅时，官网的费率表页面没有加载出来。费率接近 0 的做市商面对的是"扣费前"那一行，它仍然是负的。
- **网格边界。** 选中的训练窗口（7 天）以及 10 秒、60 秒的 LightGBM 规模都落在搜索网格的边界上，更长的窗口或更小的树可能还会略好一点。
- **厚尾下的平方损失。** LightGBM 在 60 秒上的失败，是平方损失遇到厚尾收益的失败，不能说明任何非线性模型在那里都没用。

## 复现

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python data/download.py                         # 6.83 GB，SHA-256 校验，可断点续传
.venv/bin/python data/to_parquet.py                       # 约 6 分钟
.venv/bin/python experiments/f1_data_quality.py           # 约 5 分钟
.venv/bin/python experiments/f2_build_features.py         # 约 5 分钟
.venv/bin/python experiments/f2_ofi_check.py
.venv/bin/python experiments/f3_baselines.py              # 约 3 分钟
.venv/bin/python experiments/f4_lightgbm.py tune          # 约 15 分钟
.venv/bin/python experiments/f4_lightgbm.py eval
.venv/bin/python experiments/f4_lightgbm.py analysis
.venv/bin/python experiments/f5_mm_backtest.py calibrate
.venv/bin/python experiments/f5_mm_backtest.py select
.venv/bin/python experiments/f5_mm_backtest.py test       # 约 6 分钟
.venv/bin/python experiments/f6_summary_figure.py
.venv/bin/python -m pytest                                # 108 个测试，几秒钟
.venv/bin/python -m pytest -m fulldata                    # 另外 33 个，在全部 35 天真实数据上跑
```

macOS 上 LightGBM 需要 `libomp`：运行 `brew install libomp`；没有 Homebrew 的话运行 `scripts/fix_lightgbm_macos.sh`。需要真实数据的测试在数据不存在时会自动跳过。

## 目录

```
data/download.py, data/to_parquet.py    下载 + 校验，zip → 每日 parquet
ofml/io.py, quality.py                  读取、清洗、数据质量指标
ofml/features.py, targets.py, dataset.py  特征（无前视）、目标、每日格点表
ofml/models.py, walkforward.py, evaluate.py  Ridge / LightGBM、按天滚动、指标、DM 检验、自助法
ofml/backtest_mm.py                     做市回放、markout
experiments/f1 … f6                     每一步一个脚本；输出在 results/ 和 figures/
tests/                                  141 个测试
docs/REQUIREMENTS.zh-CN.md              最初的需求文档
```

## 参考文献

- R. Cont, A. Kukanov, S. Stoikov (2014). The Price Impact of Order Book Events. *Journal of Financial Econometrics* 12(1).
- M. Avellaneda, S. Stoikov (2008). High-frequency trading in a limit order book. *Quantitative Finance* 8(3).
- F. Diebold, R. Mariano (1995). Comparing Predictive Accuracy. *Journal of Business & Economic Statistics* 13(3).
