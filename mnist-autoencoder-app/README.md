# MNIST Denoising Studio

A dark-mode **Streamlit** web application for running interactive denoising experiments with the trained **MNIST Convolutional Denoising Autoencoder** (`models/mnist_autoencoder.h5`).

## Features

- **No retraining:** Loads the saved Keras model directly via `@st.cache_resource` with automatic HDF5 cross-version compatibility handling.
- **Verified notebook parity:** Inputs are normalized to `float32` in `[0, 1]`, noisy inputs are clipped to `[0, 1]` (slider `50%` = `σ = 0.30` training noise from `AutoEncoders_Task_Submission.ipynb`), and final `ReLU` outputs are clipped to `[0, 1]`.
- **3 input modes:**
  - **Draw Digit:** `280×280` white-on-black canvas (`streamlit-drawable-canvas`) with brush width slider, Clear button, and MNIST-style center-of-mass auto-centering.
  - **Upload Image:** `.png`, `.jpg`, `.jpeg`, `.webp` upload with automatic grayscale conversion and background-polarity detection / invert toggle.
  - **Sample Digits:** Instant 10-digit (`0`–`9`) selector strip.
- **Live noise controls:** Continuous `0%–100%` slider (`σ = 0.00–0.60`), quick presets (`Clean 0%`, `Low 20%`, `Medium 45%`, `Heavy 75%`), `Gaussian` / `Salt & Pepper` / `Both` selector, seed regeneration button, and live **Noisy Input MSE** readout.
- **Side-by-side comparison cards & KPIs:** Clean Original, Noisy Input (noise badge), Denoised Output (overlaid emerald reduction badge + PNG download), Residual Error Heatmap (`|Clean − Denoised|` with compact colorbar), plus Noise Reduced (%), MSE improvement, PSNR gain (dB), MAE, and steady-state CPU inference latency.

## Quickstart

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project Structure

```text
mnist-autoencoder-app/
├── .streamlit/config.toml   # Dark theme tokens
├── app.py                   # Main Streamlit entrypoint
├── assets/sample_digits.npz # Bundled 0–9 MNIST test digits
├── models/mnist_autoencoder.h5
├── requirements.txt
├── src/
│   ├── metrics.py           # Exact noise reduction, MSE, PSNR, MAE
│   ├── model_loader.py      # Cached Keras loader & latency timing
│   ├── preprocessing.py     # Canvas/upload prep, noise injection, PNG rendering
│   ├── samples.py           # Built-in 0–9 digit loader with fallback
│   └── styles.py            # Dark studio CSS & HTML card renderers
└── tests/test_pipeline.py   # Pytest suite
```

