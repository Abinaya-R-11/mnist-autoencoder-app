"""Quantitative image denoising metrics with honest edge-case protection."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


EPS_NOISE = 1e-8
EPS_PSNR = 1e-12


@dataclass(frozen=True)
class DenoisingMetrics:
    """Container for all denoising evaluation metrics."""

    mse_noisy: float
    mse_denoised: float
    noise_reduction_pct: float | None
    psnr_noisy_db: float
    psnr_denoised_db: float
    psnr_gain_db: float | None
    mae_noisy: float
    mae_denoised: float
    residual_map: np.ndarray
    residual_mean: float
    residual_max: float
    latency_ms: float | None = None


def _to_float32_2d(image: np.ndarray) -> np.ndarray:
    """Normalize an image array to 2D float32 in the range [0, 1]."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D or (H, W, 1) image array, got shape {arr.shape}.")
    return np.clip(arr, 0.0, 1.0)


def compute_psnr(mse: float, max_val: float = 1.0) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) for images scaled to [0, max_val]."""
    if mse < EPS_PSNR:
        return math.inf
    return float(10.0 * math.log10((max_val * max_val) / mse))


def compute_metrics(
    clean: np.ndarray,
    noisy: np.ndarray,
    denoised: np.ndarray,
    latency_ms: float | None = None,
) -> DenoisingMetrics:
    """Compute exact denoising metrics comparing noisy and denoised images against clean."""
    clean_2d = _to_float32_2d(clean)
    noisy_2d = _to_float32_2d(noisy)
    denoised_2d = _to_float32_2d(denoised)

    if not (clean_2d.shape == noisy_2d.shape == denoised_2d.shape):
        raise ValueError(
            "Image shapes must match: "
            f"clean={clean_2d.shape}, noisy={noisy_2d.shape}, denoised={denoised_2d.shape}."
        )

    mse_noisy = float(np.mean((clean_2d - noisy_2d) ** 2))
    mse_denoised = float(np.mean((clean_2d - denoised_2d) ** 2))

    if mse_noisy < EPS_NOISE:
        noise_reduction_pct: float | None = None
    else:
        noise_reduction_pct = (1.0 - (mse_denoised / mse_noisy)) * 100.0

    psnr_noisy_db = compute_psnr(mse_noisy, max_val=1.0)
    psnr_denoised_db = compute_psnr(mse_denoised, max_val=1.0)

    if math.isfinite(psnr_noisy_db) and math.isfinite(psnr_denoised_db):
        psnr_gain_db: float | None = psnr_denoised_db - psnr_noisy_db
    else:
        psnr_gain_db = None

    mae_noisy = float(np.mean(np.abs(clean_2d - noisy_2d)))
    residual_map = np.abs(clean_2d - denoised_2d).astype(np.float32)
    mae_denoised = float(np.mean(residual_map))
    residual_max = float(np.max(residual_map))

    return DenoisingMetrics(
        mse_noisy=mse_noisy,
        mse_denoised=mse_denoised,
        noise_reduction_pct=noise_reduction_pct,
        psnr_noisy_db=psnr_noisy_db,
        psnr_denoised_db=psnr_denoised_db,
        psnr_gain_db=psnr_gain_db,
        mae_noisy=mae_noisy,
        mae_denoised=mae_denoised,
        residual_map=residual_map,
        residual_mean=mae_denoised,
        residual_max=residual_max,
        latency_ms=latency_ms,
    )


def format_psnr(value: float) -> str:
    """Format a PSNR value in dB cleanly, handling infinity."""
    if math.isinf(value):
        return "∞ dB"
    return f"{value:.2f} dB"


def format_noise_reduction(pct: float | None) -> str:
    """Format the noise reduction percentage with honest edge-case messaging."""
    if pct is None:
        return "N/A (Add noise)"
    if pct >= 0:
        return f"↓ {pct:.1f}% Noise Reduced"
    return f"↑ {abs(pct):.1f}% Error Added"

