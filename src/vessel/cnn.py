"""Per-cell CNN for the vessel-share target.

The model predicts a cell-level added share ``s_hat`` on the 15 x 25 grid.
The window prediction is ``y_hat = sum over observed cells of w * s_hat``,
where ``w`` is each observed cell's share of the window's linear energy,
computed from the raw dB and never fed to the convolutions. Because ``w``
sums to 1 over observed cells and ``s_hat`` is a sigmoid, ``y_hat`` stays in
[0, 1] by construction. Missing cells get ``w = 0`` and fixed-zero inputs,
so they contribute nothing to ``y_hat``.
"""

from __future__ import annotations

import json
import os
import random
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vessel.grid import N_BANDS, N_MINUTES

LEVEL_CLIP = (-5.0, 6.0)
MASK_CHANNEL = 2
# Architectures by name. v1 is the T29 model (submissions 11 and 12). v2 adds the three open changes
# of the T29 design review (D27): band-median centring with a band-position channel and clipped
# level channels, dilations (1, 2, 3), and masked mean and max pooling for the presence head.
ARCHS = {
    "v1": {"feature_version": 1, "in_channels": 3, "dilations": [1, 1, 1], "presence_pool": "mean"},
    "v2": {"feature_version": 2, "in_channels": 4, "dilations": [1, 2, 3], "presence_pool": "masked_mean_max"},
}


def _as_device(device) -> torch.device:
    return device if isinstance(device, torch.device) else torch.device(device)


def pick_device() -> torch.device:
    """CUDA first (Kaggle training, D24), then MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Seed every generator. Deterministic kernels are requested on CUDA only;
    MPS has no deterministic-algorithms switch in PyTorch 2.15. cuBLAS needs
    CUBLAS_WORKSPACE_CONFIG for deterministic matmuls, so it is set here, before
    the first CUDA call. warn_only keeps an op without a deterministic version
    from stopping a long Kaggle run; it prints a warning instead."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def cnn_features(x_db: np.ndarray, version: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the input channels and the energy weights.

    ``x_db`` is (n, 15, 25) dB with NaN for missing cells. Returns
    ``x`` of shape (n, 3, 15, 25) (version 1) or (n, 4, 15, 25) (version 2)
    float32, ``w`` of shape (n, 15, 25) float32 (each observed cell's share
    of the window's linear energy, zero on missing cells), and the observed mask.

    Version 1: channel 1 is the window-median-centred dB over 10. Channel 2
    is the dB minus the band's 20th percentile over the window's observed
    minutes, over 10. Channel 3 is the observed mask. Missing cells are 0 in
    all channels.
    Version 2 (D27): channel 1 is centred on each band's median over the
    window's observed minutes, so the static spectrum of the recorder is
    removed; channels 1 and 2 are clipped to [-5, 6]; channel 4 is the band
    position, linspace(-1, 1, 25), on every cell.
    In both versions the level channels are invariant to a constant dB offset.
    """
    if version not in (1, 2):
        raise ValueError(f"unknown feature version {version!r}")
    x_db = np.asarray(x_db, dtype=float)
    if x_db.ndim != 3 or x_db.shape[1:] != (N_MINUTES, N_BANDS):
        raise ValueError("expected shape (n, 15, 25)")
    n = len(x_db)
    observed = np.isfinite(x_db)
    if not observed.any(axis=(1, 2)).all():
        raise ValueError("a window has no observed cells")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        band_q20 = np.nanpercentile(x_db, 20, axis=1)
        band_median = np.nanmedian(x_db, axis=1)
    band_q20 = np.where(np.isfinite(band_q20), band_q20, 0.0)
    if version == 1:
        centre = np.nanmedian(x_db.reshape(n, -1), axis=1)
        rel1 = (x_db - centre[:, None, None]) / 10.0
        rel2 = (x_db - band_q20[:, None, :]) / 10.0
    else:
        band_median = np.where(np.isfinite(band_median), band_median, 0.0)
        rel1 = np.clip((x_db - band_median[:, None, :]) / 10.0, *LEVEL_CLIP)
        rel2 = np.clip((x_db - band_q20[:, None, :]) / 10.0, *LEVEL_CLIP)
    channels = [np.where(observed, rel1, 0.0), np.where(observed, rel2, 0.0), observed.astype(np.float32)]
    if version == 2:
        channels.append(np.broadcast_to(np.linspace(-1.0, 1.0, N_BANDS), x_db.shape))
    x = np.stack(channels, axis=1).astype(np.float32)

    energy = np.zeros_like(x_db)
    energy[observed] = np.power(10.0, x_db[observed] / 10.0)
    total = energy.sum(axis=(1, 2), keepdims=True)
    w = (energy / total).astype(np.float32)
    return x, w, observed


def masked_pool(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean and max of (n, C, 15, 25) features over the observed cells only; returns (n, 2C).
    Every window has at least one observed cell (cnn_features checks this)."""
    m = mask.to(h.dtype).unsqueeze(1)
    mean = (h * m).sum(dim=(2, 3)) / m.sum(dim=(2, 3))
    peak = h.masked_fill(~mask.bool().unsqueeze(1), float("-inf")).amax(dim=(2, 3))
    return torch.cat([mean, peak], dim=1)


class _ResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False)
        self.gn1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False)
        self.gn2 = nn.GroupNorm(8, channels)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(x + h)


class VesselCNN(nn.Module):
    """3 residual blocks of 3x3 convolutions, 32 channels, GroupNorm(8), SiLU.

    Heads: a 1x1 convolution to one channel with sigmoid gives ``s_hat`` per
    cell; a global-average-pool plus linear layer gives the presence logit.
    The presence head reads detached features: it is only a detector for
    diagnostics (AUC), so its loss must not move the shared layers that the
    scored share depends on. ``presence_pool="masked_mean_max"`` (CNN v2)
    pools over observed cells only, using the mask input channel.
    ``feature_version`` tells predict_windows which cnn_features to build.
    """

    def __init__(self, in_channels: int = 3, channels: int = 32, blocks: int = 3,
                 dilations=None, presence_pool: str = "mean", feature_version: int = 1):
        super().__init__()
        dilations = [1] * blocks if dilations is None else [int(d) for d in dilations]
        if len(dilations) != blocks:
            raise ValueError("one dilation per block")
        if presence_pool not in ("mean", "masked_mean_max"):
            raise ValueError(f"unknown presence pooling {presence_pool!r}")
        self.presence_pool = presence_pool
        self.feature_version = int(feature_version)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([_ResBlock(channels, d) for d in dilations])
        self.s_head = nn.Conv2d(channels, 1, 1)
        self.presence_head = nn.Linear(channels * (2 if presence_pool == "masked_mean_max" else 1), 1)

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> dict:
        h = self.stem(x)
        for block in self.blocks:
            h = block(h)
        s_hat = torch.sigmoid(self.s_head(h)).squeeze(1)
        if self.presence_pool == "mean":
            pooled = h.detach().mean(dim=(2, 3))
        else:
            pooled = masked_pool(h.detach(), x[:, MASK_CHANNEL] > 0.5)
        logit = self.presence_head(pooled).squeeze(1)
        y_hat = (w * s_hat).sum(dim=(1, 2))
        return {"y_hat": y_hat, "s_hat": s_hat,
                "presence_logit": logit, "presence": torch.sigmoid(logit)}


def cnn_loss(out: dict, y: torch.Tensor, s: torch.Tensor,
             observed: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Window squared error + 0.5 * cell share error + 0.2 * presence BCE.

    The cell term is, for each window, the sum over observed cells of
    ``w * (s_hat - s)^2``, then the mean over windows. ``w`` sums to 1 in each
    window, so this term has the same scale as the window term and does not
    depend on how many cells are observed. (A mean over cells would divide it
    by up to 375; found in the T29 design review and verified.)
    The presence target is ``y > 0``.
    """
    loss_y = ((out["y_hat"] - y) ** 2).mean()
    mask = observed.to(out["s_hat"].dtype)
    cell_err = (w * (out["s_hat"] - s) ** 2 * mask).sum(dim=(1, 2)).mean()
    presence = F.binary_cross_entropy_with_logits(
        out["presence_logit"], (y > 0).to(out["presence_logit"].dtype))
    total = loss_y + 0.5 * cell_err + 0.2 * presence
    return total, {"y": loss_y.detach(), "cell": cell_err.detach(), "presence": presence.detach()}


def fit_cnn(model: VesselCNN, data: dict, *, epochs: int, batch_size: int,
            lr: float, weight_decay: float, device, seed: int) -> list[float]:
    """AdamW training loop. ``data`` holds CPU or device tensors with keys
    ``x`` (n, 3, 15, 25), ``w``, ``s`` (n, 15, 25), ``y`` (n), ``observed``.
    Returns the mean loss per epoch."""
    device = _as_device(device)
    model = model.to(device)
    model.train()
    tensors = {key: value.to(device) for key, value in data.items()}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n = tensors["x"].shape[0]
    history = []
    for epoch in range(epochs):
        gen = torch.Generator().manual_seed(seed * 100003 + epoch)
        perm = torch.randperm(n, generator=gen).to(device)
        total, count = 0.0, 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            out = model(tensors["x"][idx], tensors["w"][idx])
            loss, _ = cnn_loss(out, tensors["y"][idx], tensors["s"][idx],
                               tensors["observed"][idx], tensors["w"][idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
            count += len(idx)
        history.append(total / count)
    return history


def predict_tensors(model: VesselCNN, x: torch.Tensor, w: torch.Tensor,
                    device, batch_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Batched inference on prepared tensors. Returns (y_hat, presence)."""
    device = _as_device(device)
    model = model.to(device).eval()
    y_parts, p_parts = [], []
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            xb = x[start:start + batch_size].to(device)
            wb = w[start:start + batch_size].to(device)
            out = model(xb, wb)
            y_parts.append(out["y_hat"].cpu().numpy())
            p_parts.append(out["presence"].cpu().numpy())
    return np.concatenate(y_parts), np.concatenate(p_parts)


def predict_windows(model: VesselCNN, x_db: np.ndarray, device=None,
                    batch_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Inference straight from a (n, 15, 25) dB array. Returns (share, score)."""
    device = pick_device() if device is None else _as_device(device)
    x, w, _ = cnn_features(x_db, model.feature_version)
    return predict_tensors(model, torch.from_numpy(x), torch.from_numpy(w),
                           device, batch_size)


def save_checkpoint(model: VesselCNN, path: Path, config: dict) -> None:
    # A JSON round trip keeps only plain types, which the weights_only loader accepts
    # (torch.__version__ is a TorchVersion object; it stopped predict.py in the T29 review).
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": json.loads(json.dumps(config))}, path)


def build_model(arch: str, channels: int = 32, blocks: int = 3) -> VesselCNN:
    """A new VesselCNN for a named architecture in ARCHS."""
    spec = ARCHS[arch]
    return VesselCNN(in_channels=spec["in_channels"], channels=channels, blocks=blocks,
                     dilations=spec["dilations"], presence_pool=spec["presence_pool"],
                     feature_version=spec["feature_version"])


def load_model(model_dir: Path, device=None) -> VesselCNN:
    """Load a CNN model directory written by train_cnn.py or logo_cnn.py."""
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    if config.get("type") != "cnn":
        raise ValueError(f"model directory is not a CNN (type {config.get('type')!r})")
    blocks = config.get("blocks", 3)
    # Keys missing from a config mean the v1 model (T29), so earlier models load unchanged.
    model = VesselCNN(in_channels=config.get("in_channels", 3),
                      channels=config.get("channels", 32), blocks=blocks,
                      dilations=config.get("dilations"),
                      presence_pool=config.get("presence_pool", "mean"),
                      feature_version=config.get("feature_version", 1))
    checkpoint = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    device = pick_device() if device is None else _as_device(device)
    return model.to(device).eval()
