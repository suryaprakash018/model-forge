"""Custom estimator with lightweight Bayesian hyper‑parameter search.

The module provides:

* ``CustomEstimator`` – a scikit‑learn compatible regressor that tunes a
  wrapped ``base_estimator`` using a simple Bayesian optimisation loop.
* ``build_prediction_pipeline`` – helper to create an ``sklearn.pipeline.Pipeline``
  that optionally includes preprocessing and the custom estimator.

Only NumPy, SciPy and scikit‑learn are used; no external optimisation packages.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
from scipy.stats import norm
from sklearn.base import (
    BaseEstimator,
    RegressorMixin,
    check_is_fitted,
    clone,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_array, check_X_y

__all__ = ["CustomEstimator", "build_prediction_pipeline"]


class CustomEstimator(BaseEstimator, RegressorMixin):
    """Regressor that automatically tunes its hyper‑parameters.

    Parameters
    ----------
    base_estimator:
        Any scikit‑learn regressor supporting ``fit`` and ``predict``. If
        ``None``, a ``Ridge`` regressor with default settings is used.
    param_space:
        Mapping of parameter name to ``(low, high)`` bounds. Only continuous
        numeric parameters are supported.
    n_iter:
        Number of Bayesian optimisation iterations (including initial random
        points). Must be ``>= 2``.
    random_state:
        Seed for reproducibility.

    Notes
    -----
    The optimiser fits a Gaussian‑process surrogate on the negative MSE
    obtained from 3‑fold cross‑validation. Expected Improvement is evaluated on
    1000 random candidates per iteration.
    """

    def __init__(
        self,
        base_estimator: RegressorMixin | None = None,
        param_space: dict[str, tuple[float, float]] | None = None,
        n_iter: int = 10,
        random_state: int | None = None,
    ) -> None:
        self.base_estimator = base_estimator
        self.param_space = param_space
        self.n_iter = n_iter
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> CustomEstimator:
        """Fit the estimator after hyper‑parameter optimisation.

        Parameters
        ----------
        X:
            Feature matrix of shape ``(n_samples, n_features)``.
        y:
            Target vector of shape ``(n_samples,)``.

        Returns
        -------
        self
        """
        X, y = check_X_y(X, y, ensure_min_samples=2, dtype=np.float64)

        if self.param_space is None:
            raise ValueError("param_space must be supplied for optimisation.")
        if self.n_iter < 2:
            raise ValueError("n_iter must be at least 2.")

        rs = random.Random(self.random_state)
        np_random = np.random.RandomState(self.random_state)

        best_params, _ = self._bayesian_search(X, y, rs, np_random, self.n_iter, self.param_space)
        estimator = self.base_estimator or self._default_estimator()
        self.best_estimator_ = clone(estimator).set_params(**best_params)
        self.best_estimator_.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict using the tuned estimator.

        Parameters
        ----------
        X:
            Feature matrix of shape ``(n_samples, n_features)``.

        Returns
        -------
        np.ndarray
            Predicted values of shape ``(n_samples,)``.
        """
        check_is_fitted(self, "best_estimator_")
        X = check_array(X, dtype=np.float64, ensure_2d=True)
        return self.best_estimator_.predict(X)

    @staticmethod
    def _default_estimator() -> RegressorMixin:
        """Fallback estimator – a simple Ridge regression."""
        from sklearn.linear_model import Ridge

        return Ridge(alpha=1.0, random_state=0)

    @staticmethod
    def _sample_params(
        space: dict[str, tuple[float, float]],
        rng: Any,
        n: int,
    ) -> list[dict[str, float]]:
        """Draw ``n`` random points from ``space``."""
        samples: list[dict[str, float]] = []
        for _ in range(n):
            point = {
                k: rng.uniform(low, high)  # type: ignore[call-arg]
                for k, (low, high) in space.items()
            }
            samples.append(point)
        return samples

    @staticmethod
    def _evaluate(
        estimator: RegressorMixin,
        X: np.ndarray,
        y: np.ndarray,
        params: dict[str, float],
    ) -> float:
        """Return negative CV MSE for ``params``."""
        est = clone(estimator).set_params(**params)
        cv = KFold(n_splits=3, shuffle=True, random_state=0)
        scores = cross_val_score(
            est,
            X,
            y,
            scoring="neg_mean_squared_error",
            cv=cv,
            n_jobs=1,
        )
        return float(np.mean(scores))

    @staticmethod
    def _expected_improvement(
        mu: np.ndarray,
        sigma: np.ndarray,
        best: float,
    ) -> np.ndarray:
        """Compute Expected Improvement."""
        with np.errstate(divide="ignore", invalid="ignore"):
            improvement = best - mu
            z = np.where(sigma == 0.0, 0.0, improvement / sigma)
            ei = improvement * norm.cdf(z) + sigma * norm.pdf(z)
            ei = np.where(sigma == 0.0, 0.0, ei)
        return ei

    def _bayesian_search(
        self,
        X: np.ndarray,
        y: np.ndarray,
        rs: random.Random,
        np_rng: np.random.RandomState,
        n_iter: int,
        space: dict[str, tuple[float, float]],
    ) -> tuple[dict[str, float], float]:
        """Run a minimal Bayesian optimisation loop.

        Returns
        -------
        best_params, best_score
        """
        # ``rs`` is kept for API compatibility; silence unused‑argument warning.
        _ = rs

        base = self.base_estimator or self._default_estimator()
        init_samples = self._sample_params(space, np_rng, n=2)
        X_obs: list[np.ndarray] = []
        y_obs: list[float] = []

        for params in init_samples:
            score = self._evaluate(base, X, y, params)
            X_obs.append(np.array(list(params.values()), dtype=np.float64))
            y_obs.append(score)

        X_obs_arr = np.vstack(X_obs)
        y_obs_arr = np.array(y_obs, dtype=np.float64)

        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(
            noise_level=1e-6, noise_level_bounds=(1e-10, 1e-1)
        )
        gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=0.0,
            normalize_y=True,
            random_state=self.random_state,
        )

        for _ in range(n_iter - 2):
            gp.fit(X_obs_arr, y_obs_arr)
            cand_params = self._sample_params(space, np_rng, n=1000)
            cand_X = np.vstack([np.array(list(p.values())) for p in cand_params])
            mu, sigma = gp.predict(cand_X, return_std=True)
            best_sofar = np.max(y_obs_arr)
            ei = self._expected_improvement(mu, sigma, best_sofar)
            idx = int(np.argmax(ei))
            next_params = cand_params[idx]
            next_score = self._evaluate(base, X, y, next_params)

            X_obs_arr = np.vstack([X_obs_arr, cand_X[idx]])
            y_obs_arr = np.append(y_obs_arr, next_score)

        best_idx = int(np.argmax(y_obs_arr))
        best_params_vals = X_obs_arr[best_idx]
        best_params = {
            name: float(val)
            for (name, _), val in zip(space.items(), best_params_vals, strict=False)
        }
        best_score = float(y_obs_arr[best_idx])
        return best_params, best_score


def build_prediction_pipeline(
    preprocessor: BaseEstimator | None = None,
    base_estimator: RegressorMixin | None = None,
    param_space: dict[str, tuple[float, float]] | None = None,
    n_iter: int = 10,
    random_state: int | None = None,
    estimator: CustomEstimator | None = None,
    use_scaler: bool = True,
) -> Pipeline:
    """Create a scikit‑learn pipeline with optional preprocessing.

    Parameters
    ----------
    preprocessor:
        Transformer implementing ``fit``/``transform``. Ignored when
        ``use_scaler`` is ``False``. If ``None`` and ``use_scaler`` is ``True``,
        a ``StandardScaler`` is used.
    base_estimator:
        Regressor to be wrapped by :class:`CustomEstimator`. Ignored when
        ``estimator`` is supplied.
    param_space:
        Hyper‑parameter bounds for the wrapped estimator. Required when a
        custom ``base_estimator`` is provided and ``estimator`` is ``None``.
    n_iter:
        Number of optimisation iterations for the wrapped estimator.
    random_state:
        Seed for reproducibility of the optimiser.
    estimator:
        Ready‑made :class:`CustomEstimator`. If supplied, other estimator‑related
        arguments are ignored.
    use_scaler:
        If ``True``, include a ``StandardScaler`` step (or the supplied
        ``preprocessor``) before the estimator. If ``False``, the pipeline
        consists only of the estimator.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Pipeline ready for ``fit``/``predict``.
    """
    if use_scaler:
        if preprocessor is None:
            preprocessor = StandardScaler()
    else:
        preprocessor = None

    if estimator is None:
        if param_space is None:
            param_space = {"alpha": (0.01, 10.0)}
        estimator = CustomEstimator(
            base_estimator=base_estimator,
            param_space=param_space,
            n_iter=n_iter,
            random_state=random_state,
        )

    steps: list[tuple[str, Any]] = []
    if use_scaler and preprocessor is not None:
        steps.append(("scaler", preprocessor))
    steps.append(("estimator", estimator))
    return Pipeline(steps)
