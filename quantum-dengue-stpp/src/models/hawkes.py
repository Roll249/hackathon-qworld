"""Multi-dimensional Hawkes Process for spatio-temporal dengue modeling."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammainc, gamma as gamma_func


class MultiDimensionalHawkes:
    """
    Multi-dimensional Hawkes process with exponential kernel and spatial coupling.

    Intensity for region i at time t:
        λᵢ(t) = μᵢ + Σⱼ ∫₀ᵗ αᵢⱼ β exp(-β(t-s)) dNⱼ(s)

    With spatial coupling:
        αᵢⱼ = α₀ × exp(-γ × distance(i,j))

    Parameters estimated via Maximum Likelihood Estimation.
    """

    def __init__(
        self,
        n_regions,
        region_coords=None,
        spatial_decay=0.1,
        temporal_decay=0.5,
        learnable_spatial_decay=True,
    ):
        self.n_regions = n_regions
        self.region_coords = region_coords  # list of (lat, lon)
        self.spatial_decay = spatial_decay
        self.temporal_decay = temporal_decay
        self.learnable_spatial_decay = learnable_spatial_decay
        self.fitted = False
        self.mu = None  # baseline intensities
        self.alpha = None  # excitation matrix
        self.beta = temporal_decay  # decay rate

        if region_coords is not None and spatial_decay > 0:
            self._build_spatial_coupling()

    def _build_spatial_coupling(self):
        """Pre-compute spatial coupling matrix based on distances."""
        n = self.n_regions
        self.spatial_weights = np.ones((n, n))
        if self.region_coords is not None:
            from ..evaluation.spatial_stats import haversine_distance
            for i in range(n):
                for j in range(n):
                    if i != j:
                        lat_i, lon_i = self.region_coords[i]
                        lat_j, lon_j = self.region_coords[j]
                        dist = haversine_distance(lat_i, lon_i, lat_j, lon_j)
                        self.spatial_weights[i, j] = np.exp(
                            -self.spatial_decay * dist
                        )
        self.spatial_weights /= self.spatial_weights.sum(axis=1, keepdims=True) + 1e-9

    def _compute_intensity_at(self, t, times, counts, i):
        """Compute intensity λᵢ(t) given history."""
        if self.mu is None:
            return 0.0

        lam = self.mu[i]
        history_mask = times < t
        t_hist = times[history_mask]
        c_hist = counts[history_mask]

        if len(t_hist) == 0:
            return lam

        dt = t - t_hist
        decay = np.exp(-self.beta * dt)
        excitation = self.alpha[i] @ (c_hist * decay)
        return max(lam + excitation, 1e-10)

    def _log_likelihood(self, params, times, region_ids, counts):
        n = self.n_regions

        mu_raw = params[:n]
        alpha_diag = params[n:2*n]
        self.mu = np.abs(mu_raw)
        self.alpha = np.zeros((n, n))
        np.fill_diagonal(self.alpha, np.abs(alpha_diag))

        if len(params) > 2*n:
            self.spatial_decay = params[2*n]
            self.beta = np.abs(params[2*n+1])
            if self.region_coords is not None:
                self._build_spatial_coupling()
                for i in range(n):
                    for j in range(n):
                        if i != j:
                            self.alpha[i, j] = self.spatial_decay * self.spatial_weights[i, j]

        T = times.max() if len(times) > 0 else 1.0

        ll = 0.0
        for i in range(n):
            mask = region_ids == i
            t_i = times[mask]
            c_i = counts[mask]

            if len(t_i) == 0:
                continue

            # Integral of baseline
            integral = self.mu[i] * T

            # Integral of excitation from all regions
            for j in range(n):
                mask_j = region_ids == j
                t_j = times[mask_j]
                c_j = counts[mask_j]
                if len(t_j) == 0:
                    continue
                for k, (tk, ck) in enumerate(zip(t_j, c_j)):
                    contrib = self.alpha[i, j] * ck * (1 - np.exp(-self.beta * (T - tk))) / self.beta
                    integral += contrib

            # Log-likelihood of events
            intensities = np.zeros(len(t_i))
            for k, t in enumerate(t_i):
                excitation = 0.0
                for j in range(n):
                    mask_j = region_ids == j
                    t_j = times[mask_j]
                    c_j = counts[mask_j]
                    past_mask = t_j < t
                    if past_mask.sum() > 0:
                        dt = t - t_j[past_mask]
                        decayed = np.exp(-self.beta * dt)
                        excitation += self.alpha[i, j] * np.sum(c_j[past_mask] * decayed)
                intensities[k] = max(self.mu[i] + excitation, 1e-10)

            ll += np.sum(np.log(intensities)) - integral

        return -ll

    def _intensity_at_times(self, t_i, all_times, all_counts, i):
        """Compute intensity at specific times for region i."""
        intensities = np.zeros(len(t_i))
        for k, t in enumerate(t_i):
            hist_mask = all_times < t
            t_hist = all_times[hist_mask]
            c_hist = all_counts[hist_mask]
            if len(t_hist) == 0:
                intensities[k] = self.mu[i]
            else:
                dt = t - t_hist
                decay = np.exp(-self.beta * dt)
                intensities[k] = max(
                    self.mu[i] + (self.alpha[i] @ (c_hist * decay)), 1e-10
                )
        return intensities

    def fit(
        self,
        times,
        region_ids,
        counts,
        max_iter=1000,
        method="L-BFGS-B",
        verbose=False,
    ):
        n = self.n_regions

        self.mu = np.abs(np.ones(n) * 0.1)
        self.alpha = np.eye(n) * 0.3
        self.beta = self.temporal_decay

        if not hasattr(self, 'spatial_weights'):
            self.spatial_weights = np.ones((n, n)) / n

        if self.region_coords is not None and self.spatial_decay > 0:
            self._build_spatial_coupling()

        initial_params = np.concatenate([
            self.mu,
            np.diag(self.alpha),
            [self.spatial_decay, self.beta] if self.learnable_spatial_decay else [],
        ])

        bounds = (
            [(1e-6, 10.0)] * len(self.mu)
            + [(1e-6, 2.0)] * len(np.diag(self.alpha))
            + ([(1e-6, 5.0), (1e-6, 10.0)] if self.learnable_spatial_decay else [])
        )

        def objective(p):
            return self._log_likelihood(p, times, region_ids, counts)

        result = minimize(
            objective,
            initial_params,
            method=method,
            bounds=bounds,
            options={"maxiter": max_iter, "disp": verbose},
        )

        self.fitted = True
        if verbose:
            print(f"    Hawkes fit: {result.message}, nit={result.nit}, fun={result.fun:.4f}")

        return self

    def predict_intensity(self, times, region_ids, counts, future_horizon=12):
        """
        Predict intensity over future time steps.
        """
        if not self.fitted:
            raise ValueError("Model not fitted. Call fit() first.")

        t_max = times.max()
        future_times = np.arange(1, future_horizon + 1) + t_max
        predictions = {}

        for i in range(self.n_regions):
            preds = []
            for t in future_times:
                lam = self._compute_intensity_at(t, times, counts, i)
                preds.append(lam)
            predictions[i] = np.array(preds)

        return predictions

    def simulate(self, T, seed=42):
        """
        Simulate events from fitted Hawkes process.

        Args:
            T: end time
            seed: random seed

        Returns:
            sim_times, sim_regions, sim_counts
        """
        if not self.fitted:
            raise ValueError("Model not fitted.")

        np.random.seed(seed)
        times, regions, cnts = [], [], []

        t = 0.0
        while t < T:
            total_rate = self.mu.sum() + self.mu.sum() * 0.1
            dt = np.random.exponential(1.0 / (total_rate + 1e-9))
            t += dt
            if t >= T:
                break

            rates = np.array([self._compute_intensity_at(t, np.array(times), np.array(cnts), i)
                             for i in range(self.n_regions)])
            rates = np.maximum(rates, 0)
            total_rate = rates.sum()

            if total_rate < 1e-10:
                continue

            probs = rates / total_rate
            i = np.random.choice(self.n_regions, p=probs)

            case_count = np.random.poisson(max(rates[i], 0.1))
            times.append(t)
            regions.append(i)
            cnts.append(max(case_count, 1))

        return np.array(times), np.array(regions), np.array(cnts)
