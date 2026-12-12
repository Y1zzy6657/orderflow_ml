"""模型、评估指标、walk-forward 切分的单元测试。"""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from ofml.config import ALL_DAYS, TEST_DAYS, TRAIN_DAYS
from ofml.evaluate import (bootstrap_mean_ci, daily_metrics, direction_accuracy, dm_test, mean_se,
                           newey_west_var_of_mean, r2_oos, spearman_ic)
from ofml.models import RidgeModel, Scaler, ZeroModel
from ofml.walkforward import segment_of, training_days, walk_forward


# ------------------------------------------------------------ 指标

def test_r2_oos_is_relative_to_zero_forecast():
    r = np.array([1.0, -2.0, 3.0])
    assert r2_oos(r, np.zeros(3)) == 0.0                    # 零预测的 R² 恰好是 0
    assert r2_oos(r, r) == 1.0
    assert r2_oos(r, -r) == pytest.approx(-3.0)             # 方向全反比零预测还差
    assert r2_oos(r, 0.5 * r) == pytest.approx(0.75)
    assert np.isnan(r2_oos(np.zeros(3), np.ones(3)))


def test_direction_accuracy_ignores_zeros():
    r = np.array([1.0, -1.0, 0.0, 2.0, -3.0])
    rhat = np.array([0.5, 0.5, 9.0, 0.0, -0.1])
    assert direction_accuracy(r, rhat) == pytest.approx(2 / 3)      # 只有第 1、2、5 个样本参与
    assert np.isnan(direction_accuracy(r, np.zeros(5)))


def test_spearman_ic():
    r = np.array([1.0, 2.0, 3.0, 4.0])
    assert spearman_ic(r, np.array([10.0, 20.0, 25.0, 99.0])) == pytest.approx(1.0)
    assert spearman_ic(r, -r) == pytest.approx(-1.0)
    assert np.isnan(spearman_ic(r, np.zeros(4)))


def test_daily_metrics_and_mean_se():
    r = np.array([1.0, 0.0, -1.0, 2.0])
    m = daily_metrics(r, np.array([0.5, 0.1, -0.5, 1.0]))
    assert m["n"] == 4 and m["frac_zero"] == 0.25
    assert m["ss0"] == 6.0 and m["sse"] == pytest.approx(0.25 + 0.01 + 0.25 + 1.0)
    assert m["r2"] == pytest.approx(1 - m["sse"] / 6.0) and m["acc"] == 1.0
    mean, se = mean_se([1.0, 2.0, 3.0, np.nan])
    assert mean == 2.0 and se == pytest.approx(1.0 / np.sqrt(3))


# ------------------------------------------------------------ DM 检验和自助法

def test_newey_west_reduces_to_iid_variance_with_zero_lags():
    d = np.array([1.0, 3.0, 2.0, 6.0, 4.0])
    assert newey_west_var_of_mean(d, 0) == pytest.approx(d.var() / len(d))


def test_newey_west_inflates_variance_under_positive_autocorrelation():
    rng = np.random.default_rng(0)
    e = rng.normal(size=5000)
    d = np.convolve(e, np.ones(5) / 5, mode="valid")        # 滑动平均：强正自相关
    assert newey_west_var_of_mean(d, 8) > 3 * newey_west_var_of_mean(d, 0)


def test_dm_test_null_and_alternative():
    rng = np.random.default_rng(1)
    rejections = sum(dm_test(rng.normal(size=14))["p"] < 0.05 for _ in range(2000))
    assert 0.02 < rejections / 2000 < 0.12                  # 原假设下大约 5% 拒绝（小样本略偏高是已知的）
    res = dm_test(rng.normal(-1.0, 0.5, size=14))
    assert res["p"] < 0.001 and res["stat"] < 0 and res["n_negative"] >= 12 and res["lags"] == 2


def test_bootstrap_ci_covers_point_and_shrinks_with_more_blocks():
    rng = np.random.default_rng(2)
    few = [rng.normal(1.0, 1.0, 200) + rng.normal(0, 0.5) for _ in range(5)]
    many = [rng.normal(1.0, 1.0, 200) + rng.normal(0, 0.5) for _ in range(80)]
    p1, lo1, hi1 = bootstrap_mean_ci(few)
    p2, lo2, hi2 = bootstrap_mean_ci(many)
    assert lo1 <= p1 <= hi1 and lo2 <= p2 <= hi2
    assert p1 == pytest.approx(np.concatenate(few).mean())
    assert (hi2 - lo2) < (hi1 - lo1)
    assert bootstrap_mean_ci(few, seed=3) == bootstrap_mean_ci(few, seed=3)      # 可复现


# ------------------------------------------------------------ 模型

def test_zero_model():
    assert (ZeroModel().fit(None, None).predict(np.ones((4, 2))) == 0).all()


def test_scaler_uses_training_statistics_only():
    rng = np.random.default_rng(0)
    train = rng.normal(5.0, 2.0, size=(10_000, 3))
    s = Scaler(clip=5.0).fit(train)
    other = rng.normal(-100.0, 50.0, size=(100, 3))             # 分布完全不同的新数据
    z = s.transform(other)
    assert np.allclose(z, np.clip((other - train.mean(0)) / train.std(0), -5, 5))
    assert np.abs(z).max() <= 5.0
    assert np.allclose(s.transform(train).mean(0), 0, atol=1e-2)
    assert (Scaler().fit(np.ones((5, 2))).transform(np.ones((5, 2))) == 0).all()     # 常数列不会除以 0


def test_ridge_with_zero_penalty_equals_least_squares():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(5_000, 6)) * np.array([1, 10, 0.1, 3, 1, 50]) + 7
    y = X @ np.array([0.5, -0.02, 3.0, 0.0, 1.0, 0.01]) + 2.0 + rng.normal(0, 0.3, 5_000)
    m = RidgeModel(lam=0.0, clip=0).fit(X, y)                    # 不截尾时应当和普通最小二乘完全一致
    beta, *_ = np.linalg.lstsq(np.c_[np.ones(len(X)), X], y, rcond=None)
    assert np.allclose(m.predict(X), np.c_[np.ones(len(X)), X] @ beta, atol=1e-8)


def test_ridge_penalty_shrinks_coefficients():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(2_000, 4))
    y = X @ np.array([1.0, -1.0, 0.5, 0.0]) + rng.normal(0, 1, 2_000)
    norms = [np.linalg.norm(RidgeModel(lam=lam).fit(X, y).coef) for lam in (0.0, 0.1, 10.0)]
    assert norms[0] > norms[1] > norms[2]
    big = RidgeModel(lam=1e9).fit(X, y)
    assert np.allclose(big.predict(X), y.mean(), atol=1e-6)      # 惩罚极大时退化成只预测均值


def test_ridge_clipping_limits_influence_of_outliers():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(5_000, 1))
    y = 0.5 * X[:, 0] + rng.normal(0, 0.1, 5_000)
    X[:5, 0], y[:5] = 200.0, -3.0          # 5 个"特征爆了但价格没跟"的样本（例如一笔巨大的挂单又撤掉）
    assert RidgeModel(clip=5.0).fit(X, y).coef[0] > 0            # 截尾后方向仍然正确
    assert RidgeModel(clip=0).fit(X, y).coef[0] < 0              # 不截尾就被这 5 个点带反


# ------------------------------------------------------------ walk-forward

def test_training_days_are_strictly_before_the_test_day():
    assert training_days(TRAIN_DAYS[5], 5) == TRAIN_DAYS[:5]
    assert training_days(TRAIN_DAYS[4], 5) == []                 # 之前不足 5 天
    for k in (1, 3, 7):
        for day in ALL_DAYS:
            tr = training_days(day, k)
            assert all(d < day for d in tr) and len(tr) in (0, k)
    # 测试段第一天的训练窗口是训练段的最后 k 天
    assert training_days(TEST_DAYS[0], 3) == TRAIN_DAYS[-3:]
    assert training_days(TEST_DAYS[2], 3) == [TRAIN_DAYS[-1], TEST_DAYS[0], TEST_DAYS[1]]
    assert segment_of(TRAIN_DAYS[0]) == "val" and segment_of(TEST_DAYS[0]) == "test"


def fake_tables(days, n=400, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for d in days:
        x = rng.normal(size=(n, 2))
        df = pd.DataFrame({"a": x[:, 0], "b": x[:, 1]})
        for h in (1, 10):
            df[f"r_{h}"] = 0.3 * x[:, 0] - 0.1 * x[:, 1] + rng.normal(0, 1, n)
        df["valid"] = True
        df.loc[:9, "valid"] = False
        out[d] = df
    return out


def test_walk_forward_does_not_see_test_day_or_future():
    """把测试日及之后所有天的数据改掉，测试日的模型（系数）必须不变。"""
    days = [dt.date(2023, 11, 1) + dt.timedelta(i) for i in range(8)]
    tables = fake_tables(days)
    fitted = {}

    def make(h, store=fitted):
        class Spy(RidgeModel):
            def fit(self, X, y):
                super().fit(X, y)
                store.setdefault(h, []).append(self.coef.copy())
                return self
        return Spy(lam=0.01)

    metrics, _ = walk_forward(tables, 3, make, ["a", "b"], test_days=[days[5]], horizons=(1, 10), days=days)
    base = {h: c[0] for h, c in fitted.items()}

    corrupted = {d: t.copy() for d, t in tables.items()}
    for d in days[5:]:
        corrupted[d][["a", "b", "r_1", "r_10"]] = 1e6 * np.random.default_rng(5).normal(size=(400, 4))
    fitted2 = {}
    metrics2, _ = walk_forward(corrupted, 3, lambda h: make(h, fitted2), ["a", "b"], test_days=[days[5]],
                               horizons=(1, 10), days=days)
    for h in (1, 10):
        assert np.array_equal(base[h], fitted2[h][0])
    assert metrics.train_first.iloc[0] == "2023-11-03" and metrics.train_last.iloc[0] == "2023-11-05"
    assert metrics.n.iloc[0] == 390                              # 只在有效行上评估
    assert metrics.r2.iloc[0] != metrics2.r2.iloc[0]             # 测试日的数据变了，指标当然会变


def test_walk_forward_metrics_and_predictions():
    days = [dt.date(2023, 11, 1) + dt.timedelta(i) for i in range(6)]
    tables = fake_tables(days, seed=1)
    metrics, preds = walk_forward(tables, 2, lambda h: RidgeModel(lam=0.0), ["a", "b"], horizons=(1,),
                                  days=days, keep_predictions=True)
    assert metrics.date.tolist() == [d.isoformat() for d in days[2:]]
    assert (metrics.r2 > 0.03).all()                             # 合成数据里确实有信号
    zero, _ = walk_forward(tables, 2, lambda h: ZeroModel(), ["a", "b"], horizons=(1,), days=days)
    assert (zero.r2 == 0).all() and zero.acc.isna().all()
    p = preds[days[3]][1]
    assert len(p) == 400 and np.isfinite(p).all()
    with pytest.raises(ValueError):
        walk_forward(tables, 2, lambda h: ZeroModel(), ["a", "b"], test_days=[days[1]], days=days)


def test_lgb_model_learns_a_nonlinear_signal():
    pytest.importorskip("lightgbm")
    from ofml.models import LGBModel
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20_000, 4))
    y = np.where(X[:, 0] * X[:, 1] > 0, 1.0, -1.0) + rng.normal(0, 0.5, 20_000)      # 纯交互项，线性模型学不到
    Xt = rng.normal(size=(5_000, 4))
    yt = np.where(Xt[:, 0] * Xt[:, 1] > 0, 1.0, -1.0)
    lgb_pred = LGBModel(n_estimators=100, min_data_in_leaf=50).fit(X, y).predict(Xt)
    ridge_pred = RidgeModel().fit(X, y).predict(Xt)
    assert r2_oos(yt, lgb_pred) > 0.8
    assert r2_oos(yt, ridge_pred) < 0.05
    again = LGBModel(n_estimators=100, min_data_in_leaf=50).fit(X, y).predict(Xt)
    assert np.array_equal(lgb_pred, again)                       # 固定随机种子，结果可复现


def test_bootstrap_diff_of_means():
    from ofml.evaluate import bootstrap_diff_of_means
    rng = np.random.default_rng(0)
    days = 30
    a = [rng.normal(-0.5, 1.0, rng.integers(200, 400)) for _ in range(days)]       # 策略 a：每笔平均 −0.5
    b = [rng.normal(-1.0, 1.0, rng.integers(300, 600)) for _ in range(days)]       # 策略 b：每笔平均 −1.0
    args = ([x.sum() for x in a], [len(x) for x in a], [x.sum() for x in b], [len(x) for x in b])
    point, lo, hi = bootstrap_diff_of_means(*args)
    assert point == pytest.approx(np.concatenate(a).mean() - np.concatenate(b).mean())
    assert lo < 0.5 < hi and lo > 0.4 and hi < 0.6                                 # 真值 0.5 在区间内，区间不含 0
    same = bootstrap_diff_of_means(args[0], args[1], args[0], args[1])
    assert same == (0.0, 0.0, 0.0)
