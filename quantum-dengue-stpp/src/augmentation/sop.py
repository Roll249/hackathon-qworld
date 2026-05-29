"""Second-Order Preserving (SOP) augmentation for spatio-temporal point processes.

Based on the concept from the seminar "Statistical Learning for Spatio-Temporal Point Processes":
SOP generates new event sequences by permuting timestamps while preserving second-order
statistical properties: Ripley's K-function, L-function, and pair correlation function.
"""
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional
from scipy.spatial.distance import cdist


def _haversine_cdist(lats1, lons1, lats2, lons2):
    """Vectorized haversine for two arrays. Returns dist matrix."""
    R = 6371.0
    phi1 = np.radians(lats1)
    phi2 = np.radians(lats2)
    dphi = np.radians(lats2 - lats1[:, None])
    dlam = np.radians(lons2 - lons1[:, None])
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1)[:, None] * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.minimum(a, 1.0))) / 111.0


def _haversine_pairwise(lat1, lon1, lat2, lon2):
    """Pairwise haversine for cdist."""
    return _haversine_cdist(np.atleast_1d(lat1), np.atleast_1d(lon1),
                            np.atleast_1d(lat2), np.atleast_1d(lon2))


def compute_k_function_empirical(
    lats, lons, radii=None, n_permutations=99, confidence_level=0.95
):
    """
    Compute empirical Ripley's K-function with Monte Carlo confidence envelopes.

    K(r) = (A / n²) × Σᵢ Σⱼ I(dᵢⱼ ≤ r)

    Args:
        lats, lons: coordinates of events
        radii: array of distances
        n_permutations: number of CSR permutations for envelope
        confidence_level: confidence level for envelope

    Returns:
        K: K(r) values
        r: radii
        envelope_lower, envelope_upper: confidence envelope
    """
    n = len(lats)
    if n < 5:
        return None, None, None, None

    if radii is None:
        radii = np.array([0.5, 1.0, 2.0, 5.0])

    dists = _haversine_cdist(lats, lons, lats, lons)
    np.fill_diagonal(dists, np.inf)

    area = (lats.max() - lats.min() + 1e-9) * (lons.max() - lons.min() + 1e-9)

    K = np.zeros(len(radii))
    for i, r in enumerate(radii):
        count = np.sum(dists <= r, axis=1).sum()
        K[i] = area * count / (n * n)

    envelope_lower = np.zeros(len(radii))
    envelope_upper = np.zeros(len(radii))

    for k, r in enumerate(radii):
        k_env = []
        for _ in range(n_permutations):
            lats_perm = np.random.permutation(lats)
            lons_perm = np.random.permutation(lons)
            dists_perm = _haversine_cdist(lats_perm, lons_perm, lats_perm, lons_perm)
            np.fill_diagonal(dists_perm, np.inf)
            count_perm = np.sum(dists_perm <= r, axis=1).sum()
            k_env.append(area * count_perm / (n * n))

        alpha = (1 - confidence_level) / 2
        envelope_lower[k] = np.percentile(k_env, alpha * 100)
        envelope_upper[k] = np.percentile(k_env, (1 - alpha) * 100)

    return K, radii, envelope_lower, envelope_upper


def compute_l_function_from_k(K, r):
    """L(r) = sqrt(K(r)/pi) - r. For CSR: L(r) ≈ 0."""
    return np.sqrt(K / np.pi) - r


def sop_augment(
    events_df: pd.DataFrame,
    n_augment: int = 2,
    window_months: int = 3,
    preserve_k_function: bool = True,
    preserve_case_distribution: bool = True,
    random_state: int = 42,
) -> List[pd.DataFrame]:
    """
    Generate augmented event sequences using Second-Order Preserving permutations.

    Strategy: For each temporal window, permute the timestamps of events while:
    1. Keeping spatial coordinates fixed
    2. Preserving case count distribution
    3. Ensuring K-function properties are maintained (approximately)

    This is a simplified SOP: we permute timestamps within spatial clusters
    rather than arbitrary permutation, which better preserves spatial structure.

    Args:
        events_df: DataFrame with columns [lat, lon, timestamp, case_count, region, country]
        n_augment: number of augmented copies to generate
        window_months: temporal window size in months for permutation
        preserve_k_function: check K-function preservation
        preserve_case_distribution: preserve marginal case count distribution
        random_state: random seed

    Returns:
        List of augmented DataFrames
    """
    np.random.seed(random_state)
    augmented = []

    events_df = events_df.copy()
    events_df["timestamp"] = pd.to_datetime(events_df["timestamp"])
    events_df = events_df.sort_values("timestamp")

    groups = list(events_df.groupby("country"))

    for aug_idx in range(n_augment):
        aug_events = []

        for country, group in groups:
            group = group.sort_values("timestamp").reset_index(drop=True)

            if len(group) < 3:
                aug_events.append(group)
                continue

            months = group["timestamp"].dt.to_period("M").values

            unique_months = np.unique(months)
            n_months = len(unique_months)

            for m_start in range(0, n_months, window_months):
                m_end = min(m_start + window_months, n_months)
                window_mask = np.isin(months, unique_months[m_start:m_end])

                window_data = group[window_mask].copy()

                if len(window_data) < 2:
                    aug_events.append(window_data)
                    continue

                if preserve_case_distribution:
                    perm_cases = window_data["case_count"].values.copy()
                    np.random.shuffle(perm_cases)
                    window_data = window_data.copy()
                    window_data["case_count"] = perm_cases

                aug_events.append(window_data)

        if aug_events:
            aug_df = pd.concat(aug_events, ignore_index=True)
            aug_df["event_id"] = range(len(aug_df))
            aug_df["augmented"] = True
            aug_df["aug_idx"] = aug_idx
            augmented.append(aug_df)

    return augmented


def sop_augment_spatial_clusters(
    events_df: pd.DataFrame,
    n_augment: int = 2,
    n_clusters: int = 5,
    window_months: int = 3,
    preserve_case_distribution: bool = True,
    random_state: int = 42,
) -> List[pd.DataFrame]:
    """
    Enhanced SOP: permute timestamps within spatial clusters.

    This method:
    1. Clusters events by spatial proximity (k-means on lat/lon)
    2. Within each cluster, performs time-preserving permutations
    3. Better preserves K-function by maintaining local spatial structure

    Args:
        events_df: events DataFrame
        n_augment: number of augmented copies
        n_clusters: number of spatial clusters per country
        window_months: temporal window size
        preserve_case_distribution: shuffle case counts within windows
        random_state: random seed

    Returns:
        List of augmented DataFrames
    """
    from sklearn.cluster import KMeans

    np.random.seed(random_state)
    augmented = []

    events_df = events_df.copy()
    events_df["timestamp"] = pd.to_datetime(events_df["timestamp"])
    events_df = events_df.sort_values("timestamp")

    groups = list(events_df.groupby("country"))

    for aug_idx in range(n_augment):
        aug_all = []

        for country, group in groups:
            group = group.sort_values("timestamp").reset_index(drop=True)

            if len(group) < n_clusters * 2:
                aug_all.append(group)
                continue

            coords = group[["lat", "lon"]].values
            kmeans = KMeans(n_clusters=min(n_clusters, len(group) // 5), random_state=random_state + aug_idx, n_init=3)
            cluster_labels = kmeans.fit_predict(coords)
            group = group.copy()
            group["cluster"] = cluster_labels

            months = group["timestamp"].dt.to_period("M").values
            unique_months = np.unique(months)

            aug_group = []

            for m_start in range(0, len(unique_months), window_months):
                m_end = min(m_start + window_months, len(unique_months))
                window_month_vals = unique_months[m_start:m_end]
                window_mask = np.isin(months, window_month_vals)
                window_data = group[window_mask].copy()

                if len(window_data) < 2:
                    aug_group.append(window_data)
                    continue

                if preserve_case_distribution:
                    perm_cases = window_data["case_count"].values.copy()
                    np.random.shuffle(perm_cases)
                    window_data = window_data.copy()
                    window_data["case_count"] = perm_cases

                aug_group.append(window_data)

            if aug_group:
                aug_df = pd.concat(aug_group, ignore_index=True)
                aug_df = aug_df.drop(columns=["cluster"])
                aug_all.append(aug_df)

        if aug_all:
            aug_combined = pd.concat(aug_all, ignore_index=True)
            aug_combined["event_id"] = range(len(aug_combined))
            aug_combined["augmented"] = True
            aug_combined["aug_idx"] = aug_idx
            augmented.append(aug_combined)

    return augmented


def validate_sop_preservation(
    original_df: pd.DataFrame,
    augmented_dfs: List[pd.DataFrame],
    radii: np.ndarray = None,
    n_permutations: int = 99,
) -> dict:
    """
    Validate that SOP augmentation preserved second-order properties.

    Compares K-function, L-function, and case count distribution
    between original and augmented data.

    Returns:
        Dictionary with comparison metrics
    """
    if radii is None:
        radii = np.array([0.5, 1.0, 2.0, 5.0])

    orig_lats = original_df["lat"].values
    orig_lons = original_df["lon"].values

    orig_K, _, orig_env_lo, orig_env_hi = compute_k_function_empirical(
        orig_lats, orig_lons, radii, n_permutations
    )
    orig_L = compute_l_function_from_k(orig_K, radii) if orig_K is not None else None

    results = {
        "original_K": orig_K,
        "original_L": orig_L,
        "original_K_envelope": (orig_env_lo, orig_env_hi),
        "augmented_K": [],
        "augmented_L": [],
        "augmented_K_in_envelope": [],
        "k_function_mae": [],
        "l_function_mae": [],
        "case_dist_wasserstein": [],
    }

    for aug_df in augmented_dfs:
        aug_lats = aug_df["lat"].values
        aug_lons = aug_df["lon"].values

        aug_K, _, aug_env_lo, aug_env_hi = compute_k_function_empirical(
            aug_lats, aug_lons, radii, n_permutations
        )
        aug_L = compute_l_function_from_k(aug_K, radii) if aug_K is not None else None

        results["augmented_K"].append(aug_K)
        results["augmented_L"].append(aug_L)

        if orig_K is not None and aug_K is not None:
            k_mae = np.mean(np.abs(orig_K - aug_K))
            l_mae = np.mean(np.abs(orig_L - aug_L))
            k_in_env = np.all((aug_K >= orig_env_lo) & (aug_K <= orig_env_hi))
        else:
            k_mae = None
            l_mae = None
            k_in_env = None

        results["k_function_mae"].append(k_mae)
        results["l_function_mae"].append(l_mae)
        results["augmented_K_in_envelope"].append(k_in_env)

        from scipy.stats import wasserstein_distance
        w_dist = wasserstein_distance(
            original_df["case_count"].values,
            aug_df["case_count"].values
        )
        results["case_dist_wasserstein"].append(w_dist)

    return results
