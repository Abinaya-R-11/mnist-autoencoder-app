"""Cached Keras model loading with cross-version HDF5 compatibility and timing."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import h5py
import numpy as np


DEFAULT_MODEL_CANDIDATES = (
    Path("models/mnist_autoencoder.keras"),
    Path("models/mnist_autoencoder.h5"),
)

# Initializer kwargs introduced in newer Keras 3.x releases (e.g. 3.15+) that
# older Keras 3.x builds (e.g. 3.12) reject when deserializing legacy .h5 configs.
_UNSUPPORTED_INIT_KEYS = frozenset({"input_axes", "output_axes"})


@dataclass(frozen=True)
class ModelMetadata:
    """Dynamic metadata inspected directly from the loaded Keras model."""

    path: Path
    filename: str
    file_size_kb: float
    framework: str
    saved_keras_version: str | None
    input_shape: tuple[int | None, ...]
    output_shape: tuple[int | None, ...]
    latent_shape: tuple[int | None, ...] | None
    total_params: int
    trainable_params: int
    final_activation: str
    layer_count: int
    layers: tuple[dict[str, str], ...]
    loaded_via: str


def find_model_path(base_dir: Path | None = None) -> Path:
    """Locate the trained MNIST autoencoder file without modifying or retraining it."""
    root = Path(base_dir) if base_dir is not None else Path(__file__).resolve().parent.parent
    for candidate in DEFAULT_MODEL_CANDIDATES:
        resolved = root / candidate
        if resolved.is_file():
            return resolved
    # Fallback: pick any .keras or .h5 artifact in models/
    models_dir = root / "models"
    if models_dir.is_dir():
        for pattern in ("*.keras", "*.h5"):
            matches = sorted(models_dir.glob(pattern))
            if matches:
                return matches[0]
    raise FileNotFoundError(
        f"No trained autoencoder model found in {models_dir}. "
        "Expected models/mnist_autoencoder.keras or models/mnist_autoencoder.h5."
    )


def _strip_unsupported_config_keys(obj: Any) -> Any:
    """Recursively strip newer initializer kwargs absent in older Keras 3.x versions."""
    if isinstance(obj, dict):
        return {
            key: _strip_unsupported_config_keys(val)
            for key, val in obj.items()
            if key not in _UNSUPPORTED_INIT_KEYS
        }
    if isinstance(obj, list):
        return [_strip_unsupported_config_keys(item) for item in obj]
    return obj


def _read_saved_keras_version(model_path: Path) -> str | None:
    """Read keras_version attribute from an HDF5 model file if available."""
    if model_path.suffix.lower() != ".h5":
        return None
    try:
        with h5py.File(model_path, "r") as handle:
            ver = handle.attrs.get("keras_version")
            if ver is None:
                return None
            return ver.decode("utf-8") if isinstance(ver, bytes) else str(ver)
    except OSError:
        return None


def _build_compat_h5_model(model_path: Path, keras_mod: Any) -> Any:
    """Reconstruct architecture from HDF5 config and load exact saved weights."""
    with h5py.File(model_path, "r") as handle:
        raw_cfg = handle.attrs.get("model_config")
        if raw_cfg is None:
            raise ValueError(f"HDF5 file {model_path} is missing 'model_config' attribute.")
        cfg_str = raw_cfg.decode("utf-8") if isinstance(raw_cfg, bytes) else str(raw_cfg)
        parsed = json.loads(cfg_str)

    sanitized = _strip_unsupported_config_keys(parsed)
    # Build Sequential explicitly from legacy HDF5 layer configs ({class_name, config})
    # because newer Keras 3.x omits 'module' in legacy .h5 JSON entries.
    if sanitized.get("class_name") == "Sequential":
        layers_cfg = sanitized.get("config", {}).get("layers", [])
        model = keras_mod.Sequential(name=sanitized.get("config", {}).get("name"))
        for layer_entry in layers_cfg:
            cls_name = layer_entry["class_name"]
            layer_cls = getattr(keras_mod.layers, cls_name)
            layer_cfg = dict(layer_entry["config"])
            # Legacy HDF5 DTypePolicy dicts work directly in Keras 3.x from_config,
            # or fall back to plain string dtype name if needed.
            if isinstance(layer_cfg.get("dtype"), dict):
                layer_cfg["dtype"] = layer_cfg["dtype"].get("config", {}).get("name", "float32")
            model.add(layer_cls.from_config(layer_cfg))
    else:
        model = keras_mod.models.model_from_json(json.dumps(sanitized))

    if not model.built:
        input_shape = sanitized.get("config", {}).get("build_input_shape")
        if input_shape:
            model.build(tuple(input_shape))

    model.load_weights(str(model_path))

    # Sanity-check that Conv/Dense weights actually populated from the HDF5 file.
    weighted_layers = [layer for layer in model.layers if layer.weights]
    if not weighted_layers:
        raise RuntimeError(f"Loaded model from {model_path} has no trainable weights.")
    return model


def _load_keras_model(model_path: Path) -> tuple[Any, str, Any, Any]:
    """Load the model without retraining, using compat fallback only if needed."""
    import tensorflow as tf
    import keras

    try:
        model = keras.models.load_model(str(model_path), compile=False)
        return model, "native", tf, keras
    except TypeError as exc:
        if model_path.suffix.lower() != ".h5":
            raise
        if "input_axes" in str(exc) or "output_axes" in str(exc) or "deserializ" in str(exc).lower():
            model = _build_compat_h5_model(model_path, keras)
            return model, "compat_h5", tf, keras
        raise


def _inspect_metadata(
    model: Any,
    model_path: Path,
    loaded_via: str,
    tf_mod: Any,
    keras_mod: Any,
) -> ModelMetadata:
    """Extract dynamic architecture and runtime metadata from the loaded model."""
    total_params = int(model.count_params())
    trainable_params = int(
        sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    )

    last_layer = model.layers[-1]
    act_attr = getattr(last_layer, "activation", None)
    if callable(act_attr):
        raw_act = getattr(act_attr, "__name__", "unknown")
    else:
        raw_act = str(act_attr or "linear")
    act_display = {"relu": "ReLU", "sigmoid": "Sigmoid", "tanh": "Tanh", "linear": "Linear"}.get(
        raw_act.lower(), raw_act
    )

    # Identify bottleneck (smallest spatial feature map) for the architecture inspector.
    latent_shape: tuple[int | None, ...] | None = None
    smallest_spatial = float("inf")
    layer_rows: list[dict[str, str]] = []
    for layer in model.layers:
        out_shape = getattr(layer, "output", None)
        shape_tuple: tuple[int | None, ...]
        if out_shape is not None and hasattr(out_shape, "shape"):
            shape_tuple = tuple(int(d) if d is not None else None for d in out_shape.shape)
        else:
            shape_tuple = tuple(getattr(layer, "output_shape", ()))

        if len(shape_tuple) == 4 and shape_tuple[1] is not None and shape_tuple[2] is not None:
            spatial = shape_tuple[1] * shape_tuple[2]
            if spatial < smallest_spatial:
                smallest_spatial = spatial
                latent_shape = shape_tuple[1:]

        layer_act = getattr(layer, "activation", None)
        act_name = getattr(layer_act, "__name__", "—") if callable(layer_act) else "—"
        layer_params = int(layer.count_params())
        shape_str = "(" + ", ".join("?" if d is None else str(d) for d in shape_tuple[1:]) + ")"
        layer_rows.append(
            {
                "name": layer.name,
                "type": layer.__class__.__name__,
                "output_shape": shape_str,
                "activation": act_name if act_name != "linear" else "—",
                "params": f"{layer_params:,}",
            }
        )

    raw_input = tuple(int(d) if d is not None else None for d in model.input_shape[1:])
    raw_output = tuple(int(d) if d is not None else None for d in model.output_shape[1:])

    tf_ver = getattr(tf_mod, "__version__", "?")
    keras_ver = getattr(keras_mod, "__version__", "?")
    framework = f"TF {tf_ver} · Keras {keras_ver}"

    return ModelMetadata(
        path=model_path,
        filename=model_path.name,
        file_size_kb=model_path.stat().st_size / 1024.0,
        framework=framework,
        saved_keras_version=_read_saved_keras_version(model_path),
        input_shape=raw_input,
        output_shape=raw_output,
        latent_shape=latent_shape,
        total_params=total_params,
        trainable_params=trainable_params,
        final_activation=act_display,
        layer_count=len(model.layers),
        layers=tuple(layer_rows),
        loaded_via=loaded_via,
    )


def load_autoencoder(model_path: str | Path | None = None) -> tuple[Any, ModelMetadata]:
    """Load and warm up the trained autoencoder model (pure Python entrypoint)."""
    resolved = Path(model_path) if model_path is not None else find_model_path()
    model, loaded_via, tf_mod, keras_mod = _load_keras_model(resolved)

    # Warm up twice so user-visible latency reflects steady-state CPU speed.
    dummy = np.zeros((1, 28, 28, 1), dtype=np.float32)
    _ = model(dummy, training=False)
    _ = model(dummy, training=False)

    metadata = _inspect_metadata(model, resolved, loaded_via, tf_mod, keras_mod)
    return model, metadata


def denoise_image(model: Any, noisy_2d: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Run single-image denoising inference, clipping outputs to [0, 1].

    Returns:
        denoised_2d: float32 array of shape (28, 28) clipped to [0.0, 1.0].
        latency_ms: steady-state inference duration in milliseconds.
        raw_max: unclipped maximum activation value returned by the model.
    """
    arr = np.asarray(noisy_2d, dtype=np.float32)
    if arr.shape == (28, 28, 1):
        batch = arr[np.newaxis, ...]
    elif arr.shape == (28, 28):
        batch = arr[np.newaxis, ..., np.newaxis]
    else:
        raise ValueError(f"Expected (28, 28) or (28, 28, 1) input, got shape {arr.shape}.")

    batch = np.clip(batch, 0.0, 1.0)

    t0 = time.perf_counter()
    raw_out = model(batch, training=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    pred = np.asarray(raw_out, dtype=np.float32)[0, ..., 0]
    raw_max = float(np.max(pred))
    denoised = np.clip(pred, 0.0, 1.0).astype(np.float32)
    return denoised, elapsed_ms, raw_max
