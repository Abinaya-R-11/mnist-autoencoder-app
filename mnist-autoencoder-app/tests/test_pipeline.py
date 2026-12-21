"""Unit and integration tests for preprocessing, metrics, samples, and model loading."""

from __future__ import annotations

import math
import os
import tempfile

import numpy as np
from PIL import Image, ImageDraw
import pytest

from src.metrics import compute_metrics, format_noise_reduction, format_psnr
from src.preprocessing import (
    add_noise,
    center_mnist_image,
    preprocess_canvas,
    preprocess_upload,
    render_heatmap_png_bytes,
    render_pixelated_png_bytes,
    suggest_invert,
)
from src.samples import load_sample_digits


def test_metrics_zero_noise_returns_none() -> None:
    clean = np.full((28, 28), 0.5, dtype=np.float32)
    m = compute_metrics(clean, clean, clean, latency_ms=1.2)
    assert m.mse_noisy == 0.0
    assert m.mse_denoised == 0.0
    assert m.noise_reduction_pct is None
    assert math.isinf(m.psnr_noisy_db)
    assert math.isinf(m.psnr_denoised_db)
    assert m.psnr_gain_db is None
    assert format_noise_reduction(m.noise_reduction_pct) == "N/A (Add noise)"
    assert format_psnr(m.psnr_noisy_db) == "∞ dB"


def test_metrics_exact_formula_positive_and_negative() -> None:
    clean = np.zeros((28, 28), dtype=np.float32)
    noisy = np.full((28, 28), 0.5, dtype=np.float32)  # MSE = 0.25
    denoised = np.full((28, 28), 0.25, dtype=np.float32)  # MSE = 0.0625
    m = compute_metrics(clean, noisy, denoised)
    assert math.isclose(m.mse_noisy, 0.25, rel_tol=1e-6)
    assert math.isclose(m.mse_denoised, 0.0625, rel_tol=1e-6)
    assert m.noise_reduction_pct is not None
    assert math.isclose(m.noise_reduction_pct, 75.0, rel_tol=1e-5)
    assert m.psnr_gain_db is not None and m.psnr_gain_db > 5.9
    assert format_noise_reduction(m.noise_reduction_pct) == "↓ 75.0% Noise Reduced"

    worse = np.full((28, 28), 0.75, dtype=np.float32)  # MSE = 0.5625
    m_worse = compute_metrics(clean, noisy, worse)
    assert m_worse.noise_reduction_pct is not None
    assert m_worse.noise_reduction_pct < 0
    assert "Error Added" in format_noise_reduction(m_worse.noise_reduction_pct)


def test_noise_determinism_clipping_and_types() -> None:
    clean = np.full((28, 28), 0.3, dtype=np.float32)

    g0 = add_noise(clean, 0.0, "Gaussian", seed=7)
    assert np.allclose(g0.image, clean)
    assert g0.sigma == 0.0

    g50_a = add_noise(clean, 50.0, "Gaussian", seed=123)
    g50_b = add_noise(clean, 50.0, "Gaussian", seed=123)
    g50_c = add_noise(clean, 50.0, "Gaussian", seed=124)
    assert math.isclose(g50_a.sigma, 0.30, rel_tol=1e-6)
    assert np.array_equal(g50_a.image, g50_b.image)
    assert not np.array_equal(g50_a.image, g50_c.image)
    assert float(g50_a.image.min()) >= 0.0 and float(g50_a.image.max()) <= 1.0

    sp = add_noise(clean, 45.0, "Salt & Pepper", seed=9)
    assert sp.sp_prob > 0.0
    assert float(sp.image.min()) >= 0.0 and float(sp.image.max()) <= 1.0

    both = add_noise(clean, 60.0, "Both", seed=9)
    assert both.sigma > 0.0 and both.sp_prob > 0.0
    assert float(both.image.min()) >= 0.0 and float(both.image.max()) <= 1.0


def test_canvas_and_upload_preprocessing() -> None:
    assert np.all(preprocess_canvas(None) == 0.0)
    rgba = np.zeros((280, 280, 4), dtype=np.uint8)
    rgba[40:180, 60:95, :3] = 255
    rgba[40:180, 60:95, 3] = 255
    centered = preprocess_canvas(rgba, auto_center=True)
    assert centered.shape == (28, 28)
    assert centered.dtype == np.float32
    assert float(centered.max()) > 0.5
    # Center of mass should be near 13.5
    grid_y, grid_x = np.indices((28, 28), dtype=np.float32)
    cy = float(np.sum(grid_y * centered) / np.sum(centered))
    cx = float(np.sum(grid_x * centered) / np.sum(centered))
    assert abs(cy - 13.5) < 2.0
    assert abs(cx - 13.5) < 2.0

    # Light background dark digit image -> suggest_invert True
    img = Image.new("RGB", (64, 64), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([24, 10, 40, 54], fill=(0, 0, 0))
    assert suggest_invert(img) is True
    up = preprocess_upload(img, invert=True, auto_center=True)
    assert up.shape == (28, 28)
    assert float(up[0, 0]) == 0.0
    assert float(up.max()) > 0.5


def test_rendering_helpers_and_samples() -> None:
    digits, _ = load_sample_digits()
    assert len(digits) == 10
    for d in range(10):
        arr = digits[d]
        assert arr.shape == (28, 28)
        assert arr.dtype == np.float32
        assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0

    png = render_pixelated_png_bytes(digits[7], size=280)
    assert png.startswith(b"\x89PNG")
    res = np.abs(digits[7] - center_mnist_image(digits[3]))
    hm_png, vmax = render_heatmap_png_bytes(res, size=280)
    assert hm_png.startswith(b"\x89PNG")
    assert 0.25 <= vmax <= 1.0


def test_model_loader_and_inference_parity() -> None:
    os.environ.setdefault("KERAS_HOME", tempfile.gettempdir())
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    from src.model_loader import denoise_image, load_autoencoder

    model, meta = load_autoencoder()
    assert meta.input_shape == (28, 28, 1)
    assert meta.output_shape == (28, 28, 1)
    assert meta.total_params == 5841

    digits, _ = load_sample_digits()
    clean = digits[7]
    noisy = add_noise(clean, 50.0, "Gaussian", seed=42).image
    denoised, latency_ms, _ = denoise_image(model, noisy)
    assert denoised.shape == (28, 28)
    assert denoised.dtype == np.float32
    assert float(denoised.min()) >= 0.0 and float(denoised.max()) <= 1.0
    assert latency_ms >= 0.0

    metrics = compute_metrics(clean, noisy, denoised, latency_ms=latency_ms)
    assert metrics.noise_reduction_pct is not None
    assert metrics.mse_denoised < metrics.mse_noisy

