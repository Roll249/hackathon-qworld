"""Neural Spatio-Temporal Point Process (NEST-style) model.

Based on: Zhu et al. "Imitation Learning of Neural Spatio-Temporal Point Processes" (ICML 2019)
and Chen et al. "Neural Spatio-Temporal Point Processes" (ICLR 2021).
"""
import torch
import torch.nn as nn
import numpy as np


class GaussianKernelMixture(nn.Module):
    """
    Mixture of Gaussian diffusion kernels for temporal intensity modeling.
    Each component k has: weight w_k, mean μ_k, variance σ_k².
    The kernel k(t) = Σₖ wₖ N(t | μₖ, σₖ²)
    """

    def __init__(self, n_components=10, time_max=12.0):
        super().__init__()
        self.n_components = n_components
        self.time_max = time_max

        log_w = torch.zeros(n_components)
        log_w.requires_grad = True
        self.log_w = nn.Parameter(log_w)

        log_mu = torch.log(
            torch.linspace(0.1, time_max * 0.9, n_components) + 1e-3
        )
        log_mu.requires_grad = True
        self.log_mu = nn.Parameter(log_mu)

        log_sig = torch.log(torch.ones(n_components) * 0.5)
        log_sig.requires_grad = True
        self.log_sig = nn.Parameter(log_sig)

    def forward(self, t):
        """Compute kernel value at times t. t can be scalar or tensor."""
        if not torch.is_tensor(t):
            t = torch.tensor(t, dtype=torch.float32)

        w = torch.softmax(self.log_w, dim=0)
        mu = torch.exp(self.log_mu)
        sig = torch.exp(self.log_sig) + 1e-3

        if t.dim() == 0:
            t = t.unsqueeze(0)

        t = t.view(-1, 1)
        diff = t - mu.view(1, -1)
        gaussians = torch.exp(-0.5 * (diff / sig.view(1, -1)) ** 2) / (
            sig.view(1, -1) * np.sqrt(2 * np.pi)
        )
        return (w.view(1, -1) * gaussians).sum(dim=1)

    def get_params(self):
        w = torch.softmax(self.log_w, dim=0).detach().numpy()
        mu = torch.exp(self.log_mu).detach().numpy()
        sig = torch.exp(self.log_sig).detach().numpy()
        return w, mu, sig


class SpatialEncoder(nn.Module):
    """Encode spatial location using Fourier features."""

    def __init__(self, input_dim=2, hidden_dim=32, n_frequencies=8):
        super().__init__()
        self.n_frequencies = n_frequencies
        freq = torch.linspace(1.0, 8.0, n_frequencies)
        self.register_buffer("freq", freq)

        self.net = nn.Sequential(
            nn.Linear(input_dim * n_frequencies * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, coords):
        """coords: (batch, 2) -> (batch, hidden_dim)"""
        x = torch.cat([torch.sin(coords * self.freq), torch.cos(coords * self.freq)], dim=1)
        return self.net(x)


class NESTModel(nn.Module):
    """
    Neural Spatio-Temporal Point Process model.

    Models the conditional intensity:
        λ*(t) = f(t | history) × g(coords | history)

    where f is a temporal intensity model (mixture of Gaussians + MLP)
    and g is a spatial probability density.
    """

    def __init__(
        self,
        n_gaussian_components=10,
        hidden_dim=64,
        spatial_dim=2,
        time_max=12.0,
        history_len=50,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.time_max = time_max
        self.history_len = history_len

        self.temporal_kernel = GaussianKernelMixture(n_gaussian_components, time_max)
        self.spatial_encoder = SpatialEncoder(2, hidden_dim, n_frequencies=8)

        self.history_mlp = nn.Sequential(
            nn.Linear(n_gaussian_components + hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

        self.temporal_intensity_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Softplus(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),
        )

        self.spatial_prob_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

        self.baseline_intensity = nn.Parameter(torch.tensor(0.1))

    def forward(self, history_times, history_coords, history_cases, query_time, query_coords):
        """
        Args:
            history_times: (batch, history_len) event times
            history_coords: (batch, history_len, 2) event coordinates
            history_cases: (batch, history_len) case counts
            query_time: scalar or (batch,) query times
            query_coords: (batch, 2) query coordinates

        Returns:
            intensity: (batch,) predicted intensity
            log_prob: (batch,) spatial log-probability
        """
        batch = history_times.shape[0]

        mask = history_times > 0
        mask = mask.float()

        dt = query_time.unsqueeze(1) - history_times
        dt = torch.clamp(dt, min=0.0)

        kernel_vals = self.temporal_kernel(dt)
        weighted_kernel = kernel_vals * history_cases * mask
        temporal_features = weighted_kernel.sum(dim=1)

        spatial_features = self.spatial_encoder(
            history_coords.mean(dim=1)
        ) * mask.sum(dim=1, keepdim=True).clamp(min=1.0) / self.history_len

        combined = torch.cat([temporal_features.unsqueeze(1), spatial_features], dim=1)
        context = self.history_mlp(combined)

        intensity = (
            self.temporal_intensity_head(context).squeeze(-1)
            + self.baseline_intensity
        )
        intensity = torch.clamp(intensity, min=1e-4, max=100.0)

        spatial_out = self.spatial_prob_head(context)
        log_prob = -0.5 * ((query_coords - spatial_out) ** 2).sum(dim=1)

        return intensity, log_prob

    def negative_log_likelihood(
        self, event_times, event_coords, event_cases, non_event_times, non_event_coords
    ):
        """
        Compute NLL loss.

        Args:
            event_times, event_coords, event_cases: true events
            non_event_times, non_event_coords: negative samples
        """
        intensity, _ = self(
            event_times, event_coords, event_cases,
            non_event_times, non_event_coords
        )
        log_intensity = torch.log(intensity + 1e-8)
        nll = -log_intensity.mean()
        return nll


def prepare_nest_training_data(events_df, history_len=50, n_negative=10):
    """
    Prepare training data for NEST model from events DataFrame.

    Returns:
        history_times: padded history event times
        history_coords: padded history coordinates
        history_cases: padded history case counts
        query_times: next event times
        query_coords: next event coordinates
        query_cases: next event case counts
    """
    events = events_df.sort_values(["country", "timestamp"]).reset_index(drop=True)
    groups = events.groupby("country")

    all_hist_times, all_hist_coords, all_hist_cases = [], [], []
    all_query_times, all_query_coords, all_query_cases = [], [], []
    all_neg_times, all_neg_coords = [], []

    for _, group in groups:
        group = group.sort_values("timestamp").reset_index(drop=True)
        for i in range(len(group) - 1):
            end_idx = i + history_len
            history = group.iloc[max(0, end_idx - history_len):i]
            query = group.iloc[i]

            if len(history) < 3:
                continue

            hist_times = history["timestamp"].values.astype(np.float64)
            hist_times = (hist_times - hist_times.min()) / (1e-9 + hist_times.max() - hist_times.min() + 1)
            hist_coords = history[["lat", "lon"]].values
            hist_cases = history["case_count"].values.astype(np.float32)
            hist_cases = hist_cases / (hist_cases.max() + 1e-9)

            query_time = query["timestamp"]
            if isinstance(query_time, pd.Timestamp):
                query_time = query_time.value
            query_time = float(query_time)
            query_time = (query_time - hist_times.min()) / (1e-9 + hist_times.max() - hist_times.min() + 1)
            query_coord = query[["lat", "lon"]].values
            query_case = float(query["case_count"])

            for _ in range(n_negative):
                neg_time = np.random.uniform(hist_times.min(), hist_times.max())
                neg_coord = group[["lat", "lon"]].sample(1).values[0]
                all_neg_times.append(neg_time)
                all_neg_coords.append(neg_coord)

            all_hist_times.append(hist_times)
            all_hist_coords.append(hist_coords)
            all_hist_cases.append(hist_cases)
            all_query_times.append(query_time)
            all_query_coords.append(query_coord)
            all_query_cases.append(query_case)

    def pad(arrs, length, value=0.0):
        result = np.full((len(arrs), length), value, dtype=np.float32)
        for i, a in enumerate(arrs):
            l = min(len(a), length)
            result[i, :l] = a[-l:]
        return result

    max_len = max(len(a) for a in all_hist_times) if all_hist_times else history_len
    max_len = min(max_len, history_len)

    return (
        pad(all_hist_times, max_len),
        pad(all_hist_coords, max_len),
        pad(all_hist_cases, max_len),
        np.array(all_query_times, dtype=np.float32),
        np.array(all_query_coords, dtype=np.float32),
        np.array(all_query_cases, dtype=np.float32),
        np.array(all_neg_times, dtype=np.float32),
        np.array(all_neg_coords, dtype=np.float32),
    )


import pandas as pd


def train_nest(
    model,
    train_data,
    val_data=None,
    epochs=100,
    lr=1e-3,
    batch_size=32,
    device="cpu",
    patience=10,
    seed=42,
):
    """Train NEST model."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    (
        hist_times, hist_coords, hist_cases,
        q_times, q_coords, q_cases,
        neg_times, neg_coords
    ) = train_data

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    n_samples = len(q_times)
    n_neg = len(neg_times)

    best_loss = float("inf")
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        perm = np.random.permutation(n_samples)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            batch_idx = perm[start:end]

            bt = torch.tensor(hist_times[batch_idx], device=device)
            bc = torch.tensor(hist_coords[batch_idx], device=device)
            bcs = torch.tensor(hist_cases[batch_idx], device=device)
            qt = torch.tensor(q_times[batch_idx], device=device)
            qc = torch.tensor(q_coords[batch_idx], device=device)

            neg_per_batch = min(batch_size, n_neg)
            neg_idx = np.random.choice(n_neg, neg_per_batch, replace=False)
            nt = torch.tensor(neg_times[neg_idx], device=device)
            nc = torch.tensor(neg_coords[neg_idx], device=device)

            intensity, _ = model(bt, bc, bcs, qt, qc)
            _, neg_log_prob = model(bt, bc, bcs, nt, nc)

            log_intensity = torch.log(intensity + 1e-8)
            loss = -log_intensity.mean() + 0.01 * neg_log_prob.mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)

        if val_data is not None:
            val_loss = evaluate_nest(model, val_data, device)
            if val_loss < best_loss:
                best_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Val: {best_loss:.4f}")

        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    return model


def evaluate_nest(model, data, device="cpu"):
    """Evaluate NEST model NLL on data."""
    model.eval()
    with torch.no_grad():
        (
            hist_times, hist_coords, hist_cases,
            q_times, q_coords, q_cases,
            neg_times, neg_coords
        ) = data

        bt = torch.tensor(hist_times, device=device)
        bc = torch.tensor(hist_coords, device=device)
        bcs = torch.tensor(hist_cases, device=device)
        qt = torch.tensor(q_times, device=device)
        qc = torch.tensor(q_coords, device=device)
        nt = torch.tensor(neg_times, device=device)
        nc = torch.tensor(neg_coords, device=device)

        intensity, _ = model(bt, bc, bcs, qt, qc)
        _, neg_log_prob = model(bt, bc, bcs, nt, nc)

        loss = -torch.log(intensity + 1e-8).mean() + 0.01 * neg_log_prob.mean()

    return loss.item()
