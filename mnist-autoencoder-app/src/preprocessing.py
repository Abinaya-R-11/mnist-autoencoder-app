"""Image preprocessing, noise injection, and crisp PNG rendering utilities."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import io
from typing import Literal

from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from PIL import Image


TARGET_SIZE = 28
NOISE_MAX_SIGMA = 0.60
SP_MAX_PROB = 0.40
BOTH_SP_MAX_PROB = 0.30

NoiseType = Literal["Gaussian", "Salt & Pepper", "Both"]

# Dark-mode residual error palette: #111827 (0 error) -> #F59E0B (Amber) -> #F43F5E (Rose)
ERROR_CMAP = LinearSegmentedColormap.from_list(
    "mnist_error_dark",
    [
        (0.00, "#111827"),
        (0.18, "#451A03"),
        (0.55, "#F59E0B"),
        (1.00, "#F43F5E"),
    ],
)


@dataclass(frozen=True)
class NoiseResult:
    """Output of deterministic noise injection with exact applied parameter metadata."""

    image: np.ndarray
    noise_pct: float
    noise_type: NoiseType
    seed: int
    sigma: float
    sp_prob: float
    summary_label: str


def _shift_image_subpixel(img: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Shift a 2D float32 image by integer rounded (dy, dx) with zero padding."""
    shift_y = int(round(dy))
    shift_x = int(round(dx))
    h, w = img.shape
    out = np.zeros_like(img, dtype=np.float32)

    src_y0 = max(0, -shift_y)
    src_y1 = min(h, h - shift_y)
    dst_y0 = max(0, shift_y)
    dst_y1 = min(h, h + shift_y)

    src_x0 = max(0, -shift_x)
    src_x1 = min(w, w - shift_x)
    dst_x0 = max(0, shift_x)
    dst_x1 = min(w, w + shift_x)

    if src_y1 > src_y0 and src_x1 > src_x0:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = img[src_y0:src_y1, src_x0:src_x1]
    return out


def center_mnist_image(gray_float: np.ndarray, threshold: float = 0.08) -> np.ndarray:
    """Center a digit MNIST-style: crop bbox, fit into 20x20, center mass at 28x28."""
    arr = np.clip(np.asarray(gray_float, dtype=np.float32), 0.0, 1.0)
    mask = arr > threshold
    if not np.any(mask):
        return np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.float32)

    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = arr[y0:y1, x0:x1]

    ch, cw = crop.shape
    scale = 20.0 / float(max(ch, cw))
    new_h = max(1, min(20, int(round(ch * scale))))
    new_w = max(1, min(20, int(round(cw * scale))))

    pil_crop = Image.fromarray((crop * 255.0).astype(np.uint8), mode="L")
    pil_resized = pil_crop.resize((new_w, new_h), Image.Resampling.LANCZOS)
    resized = np.asarray(pil_resized, dtype=np.float32) / 255.0

    canvas = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.float32)
    top = (TARGET_SIZE - new_h) // 2
    left = (TARGET_SIZE - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized

    mass = float(np.sum(canvas))
    if mass > 1e-6:
        grid_y, grid_x = np.indices(canvas.shape, dtype=np.float32)
        cy = float(np.sum(grid_y * canvas) / mass)
        cx = float(np.sum(grid_x * canvas) / mass)
        target_center = (TARGET_SIZE - 1) / 2.0
        canvas = _shift_image_subpixel(canvas, target_center - cy, target_center - cx)

    return np.clip(canvas, 0.0, 1.0).astype(np.float32)


def _fit_square_28(gray_float: np.ndarray) -> np.ndarray:
    """Aspect-preserving resize into a centered 28x28 black canvas."""
    arr = np.clip(np.asarray(gray_float, dtype=np.float32), 0.0, 1.0)
    h, w = arr.shape
    if h == TARGET_SIZE and w == TARGET_SIZE:
        return arr
    scale = TARGET_SIZE / float(max(h, w))
    new_h = max(1, min(TARGET_SIZE, int(round(h * scale))))
    new_w = max(1, min(TARGET_SIZE, int(round(w * scale))))
    pil_img = Image.fromarray((arr * 255.0).astype(np.uint8), mode="L")
    pil_resized = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    resized = np.asarray(pil_resized, dtype=np.float32) / 255.0
    canvas = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.float32)
    top = (TARGET_SIZE - new_h) // 2
    left = (TARGET_SIZE - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


def preprocess_canvas(rgba_data: np.ndarray | None, auto_center: bool = True) -> np.ndarray:
    """Convert drawable canvas RGBA buffer to normalized (28, 28) float32 in [0, 1]."""
    if rgba_data is None:
        return np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.float32)

    arr = np.asarray(rgba_data, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.float32)

    if arr.ndim == 3 and arr.shape[2] == 4:
        rgb = arr[..., :3]
        alpha = arr[..., 3:4] / 255.0
        composited = rgb * alpha
        gray = (
            0.299 * composited[..., 0]
            + 0.587 * composited[..., 1]
            + 0.114 * composited[..., 2]
        ) / 255.0
    elif arr.ndim == 3 and arr.shape[2] == 3:
        gray = (
            0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        ) / 255.0
    else:
        gray = arr / (255.0 if arr.max() > 1.0 else 1.0)

    gray = np.clip(gray, 0.0, 1.0).astype(np.float32)
    if float(gray.max()) < 0.05:
        return np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.float32)

    if auto_center:
        return center_mnist_image(gray)
    return _fit_square_28(gray)


def _pil_to_gray_float(image: Image.Image) -> np.ndarray:
    """Convert a PIL image (with optional alpha) cleanly to [0, 1] grayscale float32."""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        rgb = np.asarray(rgba, dtype=np.float32)[..., :3]
        alpha = np.asarray(rgba, dtype=np.float32)[..., 3:4] / 255.0
        opaque_mask = alpha[..., 0] > 0.1
        # If dark ink sits on transparency, composite onto white so invert works cleanly.
        bg_val = 255.0 if (np.any(opaque_mask) and float(rgb[opaque_mask].mean()) < 110.0) else 0.0
        composited = rgb * alpha + bg_val * (1.0 - alpha)
        gray = (
            0.299 * composited[..., 0]
            + 0.587 * composited[..., 1]
            + 0.114 * composited[..., 2]
        ) / 255.0
    else:
        gray = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    return np.clip(gray, 0.0, 1.0).astype(np.float32)


def suggest_invert(image: Image.Image) -> bool:
    """Heuristic: return True if an uploaded image likely has dark foreground on light bg."""
    gray = _pil_to_gray_float(image)
    h, w = gray.shape
    if h < 4 or w < 4:
        return False
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    return float(np.mean(border)) > 0.60


def preprocess_upload(
    image: Image.Image,
    invert: bool = False,
    auto_center: bool = False,
) -> np.ndarray:
    """Convert an uploaded PIL image to normalized (28, 28) float32 matching MNIST parity."""
    gray = _pil_to_gray_float(image)
    if invert:
        gray = 1.0 - gray
    gray = np.clip(gray, 0.0, 1.0).astype(np.float32)
    if auto_center:
        return center_mnist_image(gray)
    return _fit_square_28(gray)


def add_noise(
    clean_2d: np.ndarray,
    noise_pct: float,
    noise_type: NoiseType = "Gaussian",
    seed: int = 42,
) -> NoiseResult:
    """Inject deterministic noise matching notebook clipping parity: np.clip(x, 0, 1)."""
    clean = np.clip(np.asarray(clean_2d, dtype=np.float32), 0.0, 1.0)
    pct = float(np.clip(noise_pct, 0.0, 100.0))
    frac = pct / 100.0
    rng = np.random.default_rng(int(seed))

    noisy = clean.copy()
    sigma = 0.0
    sp_prob = 0.0

    if noise_type == "Gaussian":
        sigma = frac * NOISE_MAX_SIGMA
        if sigma > 0.0:
            noisy = noisy + sigma * rng.normal(loc=0.0, scale=1.0, size=clean.shape).astype(np.float32)
        summary = f"σ = {sigma:.2f}"
    elif noise_type == "Salt & Pepper":
        sp_prob = frac * SP_MAX_PROB
        if sp_prob > 0.0:
            draw = rng.random(clean.shape)
            noisy[draw < (sp_prob / 2.0)] = 0.0
            noisy[(draw >= (sp_prob / 2.0)) & (draw < sp_prob)] = 1.0
        summary = f"S&P = {sp_prob * 100.0:.1f}%"
    elif noise_type == "Both":
        sigma = frac * NOISE_MAX_SIGMA
        sp_prob = frac * BOTH_SP_MAX_PROB
        if sigma > 0.0:
            noisy = noisy + sigma * rng.normal(loc=0.0, scale=1.0, size=clean.shape).astype(np.float32)
        if sp_prob > 0.0:
            draw = rng.random(clean.shape)
            noisy[draw < (sp_prob / 2.0)] = 0.0
            noisy[(draw >= (sp_prob / 2.0)) & (draw < sp_prob)] = 1.0
        summary = f"σ = {sigma:.2f} · S&P = {sp_prob * 100.0:.1f}%"
    else:
        raise ValueError(f"Unsupported noise_type: {noise_type!r}")

    noisy = np.clip(noisy, 0.0, 1.0).astype(np.float32)
    return NoiseResult(
        image=noisy,
        noise_pct=pct,
        noise_type=noise_type,
        seed=int(seed),
        sigma=sigma,
        sp_prob=sp_prob,
        summary_label=summary,
    )


def render_pixelated_png_bytes(image_2d: np.ndarray, size: int = 280) -> bytes:
    """Render a [0, 1] 2D grayscale array to PNG bytes with nearest-neighbor upscaling."""
    arr = np.clip(np.asarray(image_2d, dtype=np.float32), 0.0, 1.0)
    u8 = np.rint(arr * 255.0).astype(np.uint8)
    pil_img = Image.fromarray(u8, mode="L")
    if size != pil_img.width or size != pil_img.height:
        pil_img = pil_img.resize((size, size), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


def render_heatmap_png_bytes(
    residual_2d: np.ndarray,
    size: int = 280,
    vmax: float | None = None,
) -> tuple[bytes, float]:
    """Render |Clean - Denoised| residual map to PNG bytes using the dark error palette."""
    arr = np.clip(np.asarray(residual_2d, dtype=np.float32), 0.0, 1.0)
    actual_vmax = float(vmax) if vmax is not None else max(float(np.max(arr)), 0.25)
    actual_vmax = min(max(actual_vmax, 0.05), 1.0)

    normalized = np.clip(arr / actual_vmax, 0.0, 1.0)
    rgba = (ERROR_CMAP(normalized) * 255.0).astype(np.uint8)
    pil_img = Image.fromarray(rgba[..., :3], mode="RGB")
    if size != pil_img.width or size != pil_img.height:
        pil_img = pil_img.resize((size, size), Image.Resampling.NEAREST)

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue(), actual_vmax


def png_bytes_to_data_uri(png_bytes: bytes) -> str:
    """Encode PNG bytes as an inline base64 data URI for zero-jitter HTML cards."""
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{b64}"

