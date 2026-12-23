# Predicting BTC price moves from order flow

![Out-of-sample R² was 6.1% at one second, 1.7% at ten seconds and 0.3% at sixty seconds on 14 test days.](docs/research-cover.png)

[Prediction results](#prediction-results) · [Market-making replay](#plugging-the-signal-into-a-market-maker) · [Reproduce](#reproduce) · [中文说明](README.zh-CN.md)

**Does a better forecast pay for trading costs?** I tested two uses for the signal on Binance BTCUSDT perpetual data. One takes liquidity. The other adjusts an [Avellaneda–Stoikov market maker's quotes](https://github.com/Y1zzy6657/market-making-sim).

**Signal.** On 14 unseen test days (BTCUSDT perpetual, March 2024), top-of-book and trade-flow features predict the next mid-price move with out-of-sample R² of **6.1% at 1 s** (LightGBM), **1.7% at 10 s** and **0.3% at 60 s** (Ridge), measured against a zero forecast.

**Taking liquidity.** The largest predicted move is 1–2 bps at 1–10 s, against 10 bps of round-trip taker fees; trading on the forecast earns under 0.7 bps gross per trade.

**Adjusting quotes.** Shifting an Avellaneda–Stoikov market maker's reservation price by the 10 s forecast cuts the 10 s markout from **−0.74 to −0.58 bps per fill** (+0.16, 95% CI +0.11 to +0.23) and improves hourly PnL by **+78 bps × units** before fees (CI +47 to +111), yet the replayed strategy still loses money: −280 per hour before fees and −1,229 after the 2 bps maker fee.

![summary](figures/summary.png)

All numbers above come from the test period, 2024-03-01 to 2024-03-14. Every model, hyperparameter and the skew strength α was chosen on November 2023 data only.

## What this project does

1. Downloads one-level quotes (`bookTicker`) and trades (`aggTrades`) for the Binance BTCUSDT perpetual from the public archive, verifies every file against the official SHA-256 checksum, and converts them to daily parquet: 35 days, 573 million quote updates, 54 million trades.
2. Builds 18 features on a 1-second grid, each using only data stamped at or before the grid time, and three targets: the mid-price return over the next 1, 10 and 60 seconds.
3. Compares a zero forecast, a linear model on order-flow imbalance (OFI) alone, Ridge on all features, and LightGBM, with walk-forward evaluation by day.
4. Feeds the forecast into the market-making replay from my earlier project, [market-making-sim](https://github.com/Y1zzy6657/market-making-sim), which found that fills on real data lose about 1.2 bps each to adverse selection. The question here is whether a few seconds of foresight reduces that loss.

## Data

| | Path on data.binance.vision | Days used | Rows |
|---|---|---|---|
| One-level quotes | `data/futures/um/daily/bookTicker/BTCUSDT/` | 35 | 572,913,311 |
| Trades | `data/futures/um/daily/aggTrades/BTCUSDT/` | 35 | 54,386,354 |

- Training and validation: 2023-11-01 to 2023-11-21 (21 days). Test: 2024-03-01 to 2024-03-14 (14 days, a strong rally with about 1.5 times the volatility).
- The futures `bookTicker` archive only covers 2023-05-16 to 2024-03-30.
- The 70 zip files total 6.83 GB. They are not in the repository; `data/download.py` fetches and verifies them.
- Timestamps: both tables use the matching-engine time (`transaction_time` for quotes, `transact_time` for trades), in Unix milliseconds. The quote file's `event_time` is dropped.

The data-quality report ([results/data_quality.csv](results/data_quality.csv)) found two problems, both handled explicitly:

| Day | Problem | Handling |
|---|---|---|
| 2023-11-21 | The raw quote file interleaves two segments of the day, so 11.4 million rows are out of order | Sorted by `update_id` on load; afterwards timestamps never decrease and no id repeats |
| 2024-03-08 | Quotes stop for 66 minutes from 16:03:07 UTC while trades continue | Grid points whose window from t − 30 s to t + 60 s touches a quote gap longer than 10 s are marked invalid; three hourly episodes are excluded from the replay |

Everything else is clean: no row with bid ≥ ask, no non-positive price or size, trade ids contiguous on all 35 days, and the trade side agrees with the prevailing quote for over 99% of trades on every day except the one with the quote gap.

## Features and targets

Grid step Δ = 1 s. The target is the mid-price return in bps, $r_{t,h} = 10^4 (m_{t+h}/m_t - 1)$ for $h \in \lbrace 1, 10, 60 \rbrace$ s.

| Feature | Windows | Meaning |
|---|---|---|
| `ofi` | 1, 5, 30 s | Order-flow imbalance of Cont, Kukanov & Stoikov (2014): net size added at the bid minus net size added at the ask |
| `tfi` | 1, 5, 30 s | Signed taker volume: buys minus sells |
| `ntr` | 1, 5, 30 s | Number of trades |
| `rv` | 1, 5, 30 s | Realized volatility of the mid-price |
| `ret` | 1, 5, 30 s | Past mid-price return |
| `imb` | now | Queue imbalance $(q^b - q^a)/(q^b + q^a)$ |
| `mpd` | now | Microprice minus mid, in bps |
| `spread` | now | Bid–ask spread in bps |

**No look-ahead** is enforced by unit tests, not by inspection: replacing every quote and trade after time t with random values, or deleting them, leaves all features at or before t bit-for-bit identical ([tests/test_features.py](tests/test_features.py), [tests/test_dataset.py](tests/test_dataset.py)). The same kind of test covers the walk-forward split and the market-making replay.

**OFI sanity check.** The contemporaneous regression $\Delta m_{[t-w,t]} = \beta \mathrm{OFI}_{[t-w,t]} + \varepsilon$ on November 2023 gives a mean daily R² of 0.37 (1 s), 0.43 (5 s) and 0.44 (30 s), reproducing the paper's finding that price changes are close to linear in OFI.

![ofi](figures/f2_ofi_contemporaneous.png)

## Prediction results

Protocol: train on the previous 7 days, predict the next day, roll forward. The training window (k = 7 days), the Ridge penalty and the LightGBM size were chosen on 2023-11-08 to 11-21 only. Each cell is the mean over days ± standard error across days.

Out-of-sample R² against a zero forecast, in percent:

| h | Model | Validation, Nov 2023 | **Test, Mar 2024** | Test, frozen Nov model |
|---|---|---|---|---|
| 1 s | OFI only | 2.00 ± 0.18 | 1.77 ± 0.25 | |
| 1 s | Ridge | 4.24 ± 0.34 | 4.34 ± 0.72 | 4.55 ± 0.59 |
| 1 s | LightGBM | 6.03 ± 0.44 | **6.09 ± 0.70** | 5.83 ± 0.69 |
| 10 s | OFI only | 1.07 ± 0.19 | 0.66 ± 0.15 | |
| 10 s | Ridge | 2.66 ± 0.46 | **1.70 ± 0.41** | 1.67 ± 0.40 |
| 10 s | LightGBM | 2.81 ± 0.51 | 1.78 ± 0.43 | 1.44 ± 0.37 |
| 60 s | OFI only | 0.17 ± 0.03 | 0.10 ± 0.04 | |
| 60 s | Ridge | 0.46 ± 0.09 | **0.31 ± 0.10** | 0.37 ± 0.11 |
| 60 s | LightGBM | 0.10 ± 0.27 | −0.60 ± 0.23 | −0.94 ± 0.22 |

On the test days Ridge's rank correlation with the realized return (IC) is 0.37, 0.17 and 0.07 at 1, 10 and 60 s, and its sign is right on 74%, 58% and 53% of the seconds in which the mid-price moved.

What the table says:

- **Predictability falls with the horizon**, from 6% at 1 s to 0.3% at 60 s. The information in the top of the book is about the next few trades; over a minute it is swamped by new information.
- **The signal survived a regime change.** At 1 s the test R² equals the validation R². At 10 s it drops from 2.7% to 1.7%. A Ridge model trained once on November and never updated does as well in March as one retrained daily; LightGBM loses a little (5.8% against 6.1% at 1 s).
- **LightGBM against Ridge** on the test days, by a Diebold–Mariano test on daily MSE differences with Newey–West variance:

| h | ΔR² (LightGBM − Ridge), percentage points | DM p-value | Days LightGBM is better | Verdict |
|---|---|---|---|---|
| 1 s | +1.75 ± 0.50 | 0.001 | 14 of 14 | significantly better |
| 10 s | +0.07 ± 0.04 | 0.41 | 9 of 14 | no significant difference |
| 60 s | −0.92 ± 0.22 | 0.0005 | 2 of 14 | significantly worse |

- **What drives it.** Permutation importance on validation days ranks queue imbalance first by a wide margin at 1 s and 10 s, then the microprice deviation and 1 s OFI. The high directional accuracy at 1 s is mostly about half-tick moves when a thin queue is about to be consumed.

![importance](figures/f4_importance.png)

### Cost check: can a taker trade on this?

No. On the test days the largest $|\hat r|$ is 1.3 bps at 1 s, 2.1 bps at 10 s and 6.7 bps at 60 s. The standard Binance USDⓈ-M taker fee is 5 bps per side, so a round trip costs 10 bps. Taking in the predicted direction whenever $|\hat r| > 0.5$ bps captures +0.61 bps (1 s), +0.64 bps (10 s) and +0.19 bps (60 s) per trade before costs. The only way to use the signal is in where to post passive quotes.

![cost](figures/f4_cost_check.png)

## Plugging the signal into a market maker

The reservation price of Avellaneda–Stoikov gets one extra term:

$$ r_t = m_t + \alpha \hat r_{t,h} \frac{m_t}{10^4} - q_t \gamma \sigma^2 (T - t) $$

With α = 0 this is the original strategy. Quotes are refreshed every second. The fill rule is the one from market-making-sim: a resting order is filled when a real aggressive trade prints at or through its price. Orders are passive only, one unit per fill, with inventory flattened at the mid-price at the end of each hour. σ and k come from the previous day's data. γ is fixed at 10⁻³ and not tuned. The model, the horizon and α were chosen on validation days by PnL after the maker fee, which selected Ridge, h = 10 s, α = 1.

Test period, 333 one-hour episodes; differences are paired by episode with a block bootstrap by day:

| | α = 0 | α = 1 | Difference (95% CI) |
|---|---|---|---|
| Markout 1 s after the fill, bps per fill | −0.667 | −0.542 | +0.125 (+0.092 to +0.163) |
| Markout 10 s after the fill | −0.740 | −0.578 | **+0.162 (+0.110 to +0.227)** |
| Markout 60 s after the fill | −0.726 | −0.583 | +0.143 (+0.095 to +0.204) |
| PnL before fees, bps × units per hour | −357.7 | −280.2 | **+77.5 (+46.8 to +111.3)** |
| PnL after the 2 bps maker fee | −1,315.8 | −1,229.3 | +86.5 (+61.3 to +115.0) |
| Fills per hour | 479 | 475 | −4.5 (−10.9 to +2.8) |
| Inventory, root mean square, units | 0.88 | 0.71 | |
| Standard deviation of hourly PnL before fees | 441 | 387 | |

![markout](figures/f5_markout_curve.png)

The signal does what it was meant to do: the average fill is followed by a smaller adverse move, inventory is smaller, and PnL is higher and less volatile. It closes 22% of the adverse-selection gap, not all of it, and the strategy loses money with or without fees.

### Robustness, and where the result is weak

| Setting on the test period | Markout 10 s, α = 1 minus α = 0 | PnL before fees per hour, difference |
|---|---|---|
| Main: fill on touch, γ = 10⁻³ | +0.162 (+0.110 to +0.227) | +77.5 (+46.8 to +111.3) |
| Fill only if the trade goes through the quote | −0.017 (−0.026 to −0.007) | +31.8 (+20.3 to +44.5) |
| γ = 3 × 10⁻⁴ | +0.131 (+0.085 to +0.198) | +92.2 (+68.2 to +117.0) |
| γ = 3 × 10⁻³ | +0.113 (+0.064 to +0.176) | +31.4 (+14.4 to +51.2) |

- **The markout gain depends on the fill rule.** If a fill requires the trade to go strictly through the quote, the per-fill markout no longer improves. PnL still improves, because the skewed quotes are filled 9% less often. The true answer sits between the two rules and depends on queue position, which one-level data cannot tell.
- **Larger α looks better before fees, but I do not trust it.** On the test period α = 4 brings PnL before fees to −61 per hour with twice as many fills (929 against 479 per hour). More fills means more exposure to the optimistic fill assumption above, and I did not measure how much of that gain would survive a realistic queue. After fees it is the worst setting. It was not selected and is reported only for completeness ([results/f5_robustness.csv](results/f5_robustness.csv)).

## Limitations

- **Fills are optimistic.** The replay assumes my order is first in the queue at its price, has no market impact, and is flattened at the mid-price for free every hour.
- **No latency.** Features use exchange timestamps. A real system sees each update some milliseconds later, and the 1 s signal is mostly queue imbalance, which decays fastest.
- **One symbol, 35 days.** The test period is a single 14-day rally. Standard errors are across 14 days.
- **Fee level.** I used the regular-user rates of 2 bps maker and 5 bps taker from Binance's fee FAQ. The fee table page itself did not load when I checked on 2026-12-11. Market makers with fee tiers near zero face the "before fees" row, which is still negative.
- **Grid edges.** The best training window (7 days) and the best LightGBM size at 10 s and 60 s are at the edge of the grids I searched, so a longer window or a smaller tree might do slightly better.
- **Squared loss on heavy tails.** LightGBM's failure at 60 s is a failure of this loss on fat-tailed returns, not evidence that no nonlinear model can work there.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python data/download.py                         # 6.83 GB, SHA-256 verified, resumable
.venv/bin/python data/to_parquet.py                       # about 6 minutes
.venv/bin/python experiments/f1_data_quality.py           # about 5 minutes
.venv/bin/python experiments/f2_build_features.py         # about 5 minutes
.venv/bin/python experiments/f2_ofi_check.py
.venv/bin/python experiments/f3_baselines.py              # about 3 minutes
.venv/bin/python experiments/f4_lightgbm.py tune          # about 15 minutes
.venv/bin/python experiments/f4_lightgbm.py eval
.venv/bin/python experiments/f4_lightgbm.py analysis
.venv/bin/python experiments/f5_mm_backtest.py calibrate
.venv/bin/python experiments/f5_mm_backtest.py select
.venv/bin/python experiments/f5_mm_backtest.py test       # about 6 minutes
.venv/bin/python experiments/f6_summary_figure.py
.venv/bin/python -m pytest                                # 108 tests, a few seconds
.venv/bin/python -m pytest -m fulldata                    # 33 more, on all 35 days of real data
```

On macOS LightGBM needs `libomp`: run `brew install libomp`, or `scripts/fix_lightgbm_macos.sh` if Homebrew is not available. Tests that need the downloaded data skip themselves when it is absent.

## Layout

```
data/download.py, data/to_parquet.py    download + checksum, zip → daily parquet
ofml/io.py, quality.py                  loading, cleaning, data-quality metrics
ofml/features.py, targets.py, dataset.py  features (no look-ahead), targets, daily grid table
ofml/models.py, walkforward.py, evaluate.py  Ridge / LightGBM, walk-forward, metrics, DM test, bootstrap
ofml/backtest_mm.py                     market-making replay, markout
experiments/f1 … f6                     one script per step; outputs in results/ and figures/
tests/                                  141 tests
docs/REQUIREMENTS.zh-CN.md              the original project brief
```

## References

- R. Cont, A. Kukanov, S. Stoikov (2014). The Price Impact of Order Book Events. *Journal of Financial Econometrics* 12(1).
- M. Avellaneda, S. Stoikov (2008). High-frequency trading in a limit order book. *Quantitative Finance* 8(3).
- F. Diebold, R. Mariano (1995). Comparing Predictive Accuracy. *Journal of Business & Economic Statistics* 13(3).
