"""预测模型。统一接口：fit(X, y) 之后 predict(X)，X 是 (样本数, 特征数) 的数组。

- ZeroModel：永远预测 0（基准）。
- RidgeModel：线性回归 + L2 惩罚。先用训练窗口的均值/标准差做标准化并截尾到 ±clip 个标准差
  （订单流特征尾部很重，不截尾的话个别极端样本会主导系数）。标准化用的统计量只来自训练窗口。
- LGBModel：LightGBM 回归树，用来看非线性和特征交互能不能在 Ridge 之上再提取出信号。
"""
from __future__ import annotations

import numpy as np


class ZeroModel:
    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X))


class Scaler:
    """z = clip((x − μ)/σ, −c, c)，μ 和 σ 来自 fit 时看到的数据（训练窗口）。"""

    def __init__(self, clip: float = 5.0):
        self.clip = clip

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mu = X.mean(axis=0)
        sd = X.std(axis=0)
        self.sd = np.where(sd > 0, sd, 1.0)
        return self

    def transform(self, X):
        Z = (np.asarray(X, dtype=np.float64) - self.mu) / self.sd
        return np.clip(Z, -self.clip, self.clip) if self.clip else Z


class RidgeModel:
    """最小化 (1/n)·Σ(y − b0 − z·β)² + λ·|β|²，z 是标准化后的特征，截距 b0 不惩罚。λ = 0 就是 OLS。"""

    def __init__(self, lam: float = 0.0, clip: float = 5.0):
        self.lam = lam
        self.scaler = Scaler(clip)

    def fit(self, X, y):
        Z = self.scaler.fit(X).transform(X)
        y = np.asarray(y, dtype=np.float64)
        self.z_mean = Z.mean(axis=0)
        y_mean = y.mean()
        Zc = Z - self.z_mean
        n = len(y)
        # 这台机器（Apple 芯片 + numpy 2.0 + Accelerate）做矩阵乘法时会报虚假的浮点警告，
        # 结果本身是对的（tests/test_models.py 里和 lstsq 对过），所以这里把警告关掉。
        with np.errstate(all="ignore"):
            A = Zc.T @ Zc / n + self.lam * np.eye(Zc.shape[1])
            b = Zc.T @ (y - y_mean) / n
        self.coef = np.linalg.solve(A, b)
        self.intercept = y_mean - float(np.dot(self.z_mean, self.coef))
        return self

    def predict(self, X):
        Z = self.scaler.transform(X)
        with np.errstate(all="ignore"):
            return Z @ self.coef + self.intercept


LGB_DEFAULTS = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_data_in_leaf=500,
                    bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8, lambda_l2=1.0, max_bin=255,
                    num_threads=0, verbose=-1, seed=0)


class LGBModel:
    """LightGBM 回归（平方损失）。n_estimators 是树的棵数，其余参数直接传给 LightGBM。"""

    def __init__(self, n_estimators: int = 200, **params):
        self.n_estimators = n_estimators
        self.params = {**LGB_DEFAULTS, **params}

    def fit(self, X, y):
        import lightgbm as lgb          # 用到时才导入：没装 LightGBM 也能跑 F1–F3
        data = lgb.Dataset(np.asarray(X, dtype=np.float32), label=np.asarray(y, dtype=np.float32))
        self.model = lgb.train(self.params, data, num_boost_round=self.n_estimators)
        return self

    def predict(self, X):
        return self.model.predict(np.asarray(X, dtype=np.float32))
