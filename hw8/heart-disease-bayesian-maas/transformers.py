"""
Слой ML-логики (sklearn.Pipeline):
1. HeartDiseaseFeatureTransformer — пользовательский этап предобработки медицинских данных.
2. BayesianLogisticRegression — байесовская логистическая регрессия (MCMC/VI через PyMC)
   с легким матричным инференсом на NumPy и оценкой эпистемической неопределенности.
"""

from typing import TypedDict

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin


class BayesianUncertaintyResult(TypedDict):
    posterior_probability: float
    uncertainty_std: float
    credible_interval_95: list[float]


class HeartDiseaseFeatureTransformer(BaseEstimator, TransformerMixin):
    """Пользовательский этап Pipeline с учетом медицинской специфики датасета Heart Disease."""

    def __init__(self, smoothing: float = 10.0):
        self.smoothing = smoothing
        self.cat_cols_ = ["cp", "restecg", "slope", "thal"]
        self.zero_as_nan_cols_ = ["trestbps", "chol"]

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None):
        self.feature_names_in_ = list(X.columns)
        X_copy = X[self.feature_names_in_].copy()

        # Физиологически невозможные нули в давлении и холестерине заменяем на медиану строго по train
        self.medians_: dict[str, float] = {}
        for col in self.zero_as_nan_cols_:
            valid_values = X_copy.loc[X_copy[col] > 0, col]
            self.medians_[col] = float(valid_values.median()) if len(valid_values) > 0 else 0.0

        # Байесовское сглаженное кодирование (Empirical Bayes Shrinkage) для категорий
        self.prior_mean_ = float(np.mean(y)) if y is not None else 0.5
        self.target_encodings_: dict[str, dict[int, float]] = {}

        if y is not None:
            y_series = pd.Series(y, index=X_copy.index)
            for col in self.cat_cols_:
                stats = y_series.groupby(X_copy[col]).agg(["count", "mean"])
                smoothed = (stats["count"] * stats["mean"] + self.smoothing * self.prior_mean_) / (
                    stats["count"] + self.smoothing
                )
                self.target_encodings_[col] = {int(k): float(v) for k, v in smoothed.to_dict().items()}

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X[self.feature_names_in_].copy()

        for col in self.zero_as_nan_cols_:
            df[col] = df[col].replace(0, np.nan).fillna(self.medians_[col])

        # Кардиологические индексы (Domain Priors)
        max_hr_expected = 208.0 - 0.7 * df["age"]  # Формула Танака
        df["hr_reserve_ratio"] = df["thalach"] / max_hr_expected
        df["rate_pressure_product"] = (df["trestbps"] * df["thalach"]) / 1000.0  # Индекс Робинсона
        df["log_chol"] = np.log1p(df["chol"])

        for col in self.cat_cols_:
            mapping = self.target_encodings_.get(col, {})
            df[f"{col}_bayes_enc"] = df[col].map(mapping).fillna(self.prior_mean_)
            df = df.drop(columns=[col])

        return df


class BayesianLogisticRegression(BaseEstimator, ClassifierMixin):
    """Sklearn-совместимая байесовская логистическая регрессия с оценкой неопределенности."""

    _estimator_type = "classifier"

    def __init__(
        self,
        prior_sigma: float = 1.0,
        method: str = "mcmc",
        draws: int = 1000,
        tune: int = 1000,
        random_seed: int = 42,
    ):
        self.prior_sigma = prior_sigma
        self.method = method
        self.draws = draws
        self.tune = tune
        self.random_seed = random_seed

    def fit(self, X: np.ndarray, y: np.ndarray):
        # Ленивый импорт PyMC: нужен только на этапе обучения, в runtime-контейнер не попадает
        import pymc as pm

        self.classes_ = np.unique(y)
        n_features = X.shape[1]

        with pm.Model():
            weights = pm.Normal("weights", mu=0.0, sigma=self.prior_sigma, shape=n_features)
            intercept = pm.Normal("intercept", mu=0.0, sigma=2.5)

            logits = intercept + pm.math.dot(X, weights)
            pm.Bernoulli("y_obs", logit_p=logits, observed=y)

            if self.method == "mcmc":
                trace = pm.sample(
                    draws=self.draws,
                    tune=self.tune,
                    chains=2,
                    cores=1,
                    progressbar=False,
                    random_seed=self.random_seed,
                )
            else:
                approx = pm.fit(n=15000, method="advi", progressbar=False, random_seed=self.random_seed)
                trace = approx.sample(draws=self.draws * 2, random_seed=self.random_seed)

            self.weights_samples_ = trace.posterior["weights"].values.reshape(-1, n_features)
            self.intercept_samples_ = trace.posterior["intercept"].values.reshape(-1)

        return self

    def predict_posterior_samples(self, X: np.ndarray) -> np.ndarray:
        logits = self.intercept_samples_[:, None] + self.weights_samples_ @ X.T
        return expit(logits)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        posterior_probs = self.predict_posterior_samples(X)
        mean_p1 = posterior_probs.mean(axis=0)
        return np.vstack([1.0 - mean_p1, mean_p1]).T

    def predict_with_uncertainty(self, X: np.ndarray, ci: float = 0.95) -> list[BayesianUncertaintyResult]:
        posterior_probs = self.predict_posterior_samples(X)
        alpha = (1.0 - ci) / 2.0
        results: list[BayesianUncertaintyResult] = []
        for i in range(X.shape[0]):
            p_samples = posterior_probs[:, i]
            mean_p = float(p_samples.mean())
            low, high = np.quantile(p_samples, [alpha, 1.0 - alpha])
            results.append(
                {
                    "posterior_probability": round(mean_p, 4),
                    "uncertainty_std": round(float(p_samples.std()), 4),
                    "credible_interval_95": [round(float(low), 4), round(float(high), 4)],
                }
            )
        return results

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
