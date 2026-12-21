"""Built-in sample MNIST digits (0-9) loader with offline-safe fallback."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ASSETS_SAMPLES_PATH = Path(__file__).resolve().parent.parent / "assets" / "sample_digits.npz"


def _generate_fallback_digits() -> dict[int, np.ndarray]:
    """Generate clean 28x28 fallback digits 0-9 if assets/sample_digits.npz is absent."""
    digits: dict[int, np.ndarray] = {}
    font = None
    for candidate in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "arial.ttf"):
        try:
            font = ImageFont.truetype(candidate, size=24)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()

    for digit in range(10):
        img = Image.new("L", (28, 28), color=0)
        draw = ImageDraw.Draw(img)
        text = str(digit)
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x = (28 - tw) // 2 - bbox[0]
        y = (28 - th) // 2 - bbox[1]
        draw.text((x, y), text, fill=255, font=font)
        digits[digit] = (np.asarray(img, dtype=np.float32) / 255.0).clip(0.0, 1.0)
    return digits


def load_sample_digits(npz_path: Path | None = None) -> tuple[dict[int, np.ndarray], str]:
    """Return 10 normalized (28, 28) float32 digits keyed by 0..9 and source label."""
    target = Path(npz_path) if npz_path is not None else ASSETS_SAMPLES_PATH
    if target.is_file():
        with np.load(target) as data:
            digits: dict[int, np.ndarray] = {}
            if "images" in data and "labels" in data:
                images = data["images"]
                labels = data["labels"]
                for img, lbl in zip(images, labels):
                    arr = np.asarray(img, dtype=np.float32)
                    if arr.ndim == 3 and arr.shape[-1] == 1:
                        arr = arr[..., 0]
                    if arr.max() > 1.0:
                        arr = arr / 255.0
                    digits[int(lbl)] = np.clip(arr, 0.0, 1.0).astype(np.float32)
                if len(digits) == 10:
                    return dict(sorted(digits.items())), "mnist_test"
            else:
                for d in range(10):
                    key = f"digit_{d}"
                    if key in data:
                        arr = np.asarray(data[key], dtype=np.float32)
                        if arr.max() > 1.0:
                            arr = arr / 255.0
                        digits[d] = np.clip(arr, 0.0, 1.0).astype(np.float32)
                if len(digits) == 10:
                    return digits, "mnist_test"
    return _generate_fallback_digits(), "rendered_fallback"

