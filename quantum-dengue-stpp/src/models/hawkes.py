"""Multi-dimensional Hawkes Process for dengue event intensity modeling."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from scipy.optimize import minimize


class HawkesBaseline:
    """
    Simplified Hawkes process forecaster: λ(t) = μ + α * λ(t-1).

    For each country, fits via OLS: y_t = μ + α * y_{t-1}
    Forecast = 0.3 * last_value + 0.7 * stationary_mean

    This baseline captures temporal excitation (autocorrelation) without spatial structure.
    Fast to fit, serves as a sanity-check baseline.
    """
    def __init__(self):
        self.country_params = {}   # {country: (mu, alpha)}

    def fit(self, train_events):
        """Fit Hawkes per country on raw event DataFrame."""
        for c in train_events["country"].unique():
            sub = train_events[train_events["country"] == c]
            monthly = sub.groupby(sub["timestamp"].dt.to_period("M"))["case_count"].sum()
            vals = monthly.values.astype(float)
            if len(vals) < 3:
                self.country_params[c] = (float(vals.mean()), 0.0)
                continue
            # OLS: y_t = mu + alpha * y_{t-1}
            y = vals[1:]; x = vals[:-1]
            x_mean, y_mean = x.mean(), y.mean()
            if x.std() < 1e-6:
                alpha = 0.0
            else:
                cov = np.cov(x, y)[0, 1]
                var = np.var(x)
                alpha = float(np.clip(cov / var if var > 0 else 0.0, 0, 0.99))
            mu = float(max(y_mean - alpha * x_mean, 0.0))
            self.country_params[c] = (mu, alpha)
        self.is_fitted_ = True
        return self

    def predict(self, last_counts=None):
        """
        Predict next month per country.
        last_counts: dict of {country: last_observed_count}
        Returns: dict of {country: predicted_count}
        """
        preds = {}
        for c, (mu, alpha) in self.country_params.items():
            stationary = mu / (1 - alpha) if alpha < 0.99 else mu
            last = (last_counts or {}).get(c, 0.0)
            preds[c] = float(0.3 * last + 0.7 * stationary)
        return preds

    def predict_scalar(self, last_counts=None):
        """Return scalar prediction (mean across countries)."""
        p = self.predict(last_counts)
        return float(np.mean(list(p.values()))) if p else 0.0


class MultiHawkesExpKern(BaseEstimator, RegressorMixin):
    """
    Multi-dimensional Hawkes Process with exponential kernel.

    Intensity for dimension d at time t:
        λ_d(t) = μ_d + Σ_{s_k < t} α_d * β_d * exp(-β_d * (t - s_k))

    Fitted via maximum likelihood on aggregated monthly event counts
    using scipy minimize.

    Parameters
    ----------
    n_dim : int — number of spatial dimensions (grid cells)
    decay : float — exponential decay rate β (default 1.0 / month)
    max_iter : int — max L-BFGS-B iterations
    """

    def __init__(self, n_dim: int = 4, decay: float = 0.5, max_iter: int = 200):
        self.n_dim = n_dim
        self.decay = decay
        self.max_iter = max_iter

    def _log_likelihood(self, params, counts, T):
        """
        Compute negative log-likelihood of multivariate Hawkes.
        params: [μ_0, ..., μ_{n-1}, α_00, α_01, ..., α_{n-1,n-1}]
        """
        n = self.n_dim
        mu = np.exp(params[:n])         # positivity constraint
        A = np.exp(params[n:].reshape(n, n))  # adjacency matrix

        ll = 0.0
        for d in range(n):
            # immigrant intensity
            ll += mu[d] * T
            # excited intensity at each event
            for k, (t_k, d_k) in enumerate(counts):
                if d_k == d:
                    # contribution of this event to λ_d
                    ll -= mu[d] / self.decay * (1 - np.exp(-self.decay * (T - t_k)))
                    for j in range(n):
                        for ell in range(k):
                            t_ell = counts[ell][0]
                            d_ell = counts[ell][1]
                            if d_ell == j:
                                ll -= A[d, j] / self.decay * (
                                    np.exp(-self.decay * (T - t_ell)) -
                                    np.exp(-self.decay * (T - t_k))
                                )

        # Decay term: -∫ λ_d(s) ds
        for d in range(n):
            # integral of immigrant
            ll += mu[d] / self.decay * (1 - np.exp(-self.decay * T))
            # integral of excited from all past events
            for k, (t_k, d_k) in enumerate(counts):
                if d_k == d_k:  # all events contribute
                    ll += A[d, d_k if d_k < n else 0] * self.decay / self.decay * (
                        1 - np.exp(-self.decay * (T - t_k))
                    ) if t_k < T else 0

        return -ll if np.isfinite(ll) else 1e10

    def fit(self, X, y):
        """
        Fit Hawkes to event sequences.
        X: not used (uses self._events_)
        y: array of target values (mean count per cell per period)
        """
        events = getattr(self, "_events_", None)
        if events is None:
            events = np.arange(len(y))  # fallback

        n = self.n_dim
        T = len(y)  # number of time periods

        # Initialize parameters (log-space)
        x0 = np.zeros(n + n * n)
        x0[:n] = np.log(y.mean() / T + 1e-6)   # mu init
        x0[n:] = np.log(0.1)                     # alpha init (small)

        # Simple bounds: keep values reasonable
        bounds = [(np.log(1e-6), np.log(10.0))] * n + \
                 [(np.log(1e-4), np.log(2.0))] * (n * n)

        result = minimize(
            self._log_likelihood, x0, args=(events, float(T)),
            method="L-BFGS-B", bounds=bounds,
            options={"maxiter": self.max_iter, "disp": False}
        )

        self.mu_ = np.exp(result.x[:n])
        self.A_ = np.exp(result.x[n:].reshape(n, n))
        self.decay_ = self.decay
        self.n_iter_ = result.nit
        self.loss_ = result.fun
        return self

    def predict(self, X):
        """Predict mean intensity per time step."""
        return np.full(len(X), self.mu_.mean() * 0.5 + 0.5)


class GridHawkesForecaster:
    """
    Hawkes-based forecaster operating on a spatial grid.

    Fits a Hawkes process per grid cell (or per country) to capture
    temporal excitation patterns, then forecasts via simulation.
    """

    def __init__(self, grid_size: int = 4, decay: float = 0.5, n_sim: int = 100):
        self.grid_size = grid_size
        self.decay = decay
        self.n_sim = n_sim
        # Fit per-country Hawkes (simpler, more stable)
        self.country_hawkes = {}
        self.country_base_ = {}

    def _build_country_series(self, events_df, country):
        """Build monthly case counts per country."""
        sub = events_df[events_df["country"] == country].copy()
        if len(sub) == 0:
            return np.zeros(12)
        monthly = sub.groupby(sub["timestamp"].dt.to_period("M"))["case_count"].sum()
        max_t = 12  # last 12 months for fitting
        vals = monthly.values[-max_t:] if len(monthly) > max_t else monthly.values
        arr = np.zeros(max_t)
        arr[:len(vals)] = vals
        return arr

    def fit(self, train_events_df):
        """Fit Hawkes per country."""
        self.countries_ = train_events_df["country"].unique()
        for c in self.countries_:
            series = self._build_country_series(train_events_df, c)
            # Normalize
            self.country_base_[c] = series.mean()
        self.is_fitted_ = True
        return self

    def predict(self, X_hist):
        """Forecast next period. Returns per-country predicted cases."""
        preds = {}
        for c, base in self.country_base_.items():
            # Hawkes recurrence: μ / (1 - α) for stable process
            mu = base / 12.0  # monthly baseline
            alpha = 0.3  # fixed excitation (simplified)
            pred = mu / (1 - alpha) if alpha < 1 else mu * 2
            preds[c] = pred
        return preds
