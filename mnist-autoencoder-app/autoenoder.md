# Role & Objective
Act as a Principal ML Engineer and Senior Frontend UI/UX Designer. Build a production-grade, modern dark-mode **Streamlit** web app for my trained **MNIST Convolutional Denoising Autoencoder**.

# Model & Source Files (Strict — Do NOT Retrain)
- **Model file:** `models/mnist_autoencoder.keras` (TensorFlow/Keras, loaded with `tensorflow-cpu` only)
- **Source notebook:** `AutoEncoders_Task_Submission.ipynb`
- **Task:** Self-supervised image denoising (noisy `28×28×1` grayscale → clean `28×28×1` grayscale)
- **Format:** `float32` normalized to `[0, 1]`, `sigmoid` final activation, trained with `mean_squared_error` loss.
- Inspect `AutoEncoders_Task_Submission.ipynb` first to verify exact preprocessing/clipping parity, and cache the loaded model with `@st.cache_resource`.

# Visual Design System
Create a sleek, Linear/Vercel-inspired AI studio UI (configured via `.streamlit/config.toml` + scoped custom CSS):
- **Palette:** Background `#0B0F19`, Card Surface `#111827` with `1px solid rgba(255,255,255,0.08)` borders (`14px` radius), Primary Accent `#6366F1`, Metric Highlight `#22D3EE`, Success/Reduction Badge `#10B981`, Error Heatmap `#F59E0B → #F43F5E`.
- **Typography:** `Inter` (UI) and `JetBrains Mono` (metrics, shapes, percentages).
- **Polish:** Hide default Streamlit hamburger menu, footer, and excess top padding; upscale `28×28` MNIST images crisply using nearest-neighbor (`image-rendering: pixelated`); responsive layout for desktop and mobile.

# Core Features & Interactive Workflows
1. **Header Bar:** App title, concise 1-line subtitle, and dynamic model metadata badges (Framework, Input Shape `(28, 28, 1)`, Total Parameters).
2. **Input Panel (3 Tabs):**
   - **Draw Digit:** Smooth white-on-black `280×280` canvas (`streamlit-drawable-canvas`) with brush width slider, Clear button, and auto-centering toggle.
   - **Upload Image:** Accept `.png`, `.jpg`, `.jpeg`, `.webp` with automatic grayscale conversion and color-invert toggle.
   - **Sample Digits:** Quick-select strip of 10 built-in digits (`0`–`9`) so visitors can test immediately.
3. **Interactive Noise Level Controls (Always Visible & Live-Updating):**
   - **Noise Level Slider:** Continuous slider from **`0%` to `100%`** (mapping cleanly to Gaussian `σ = 0.00` to `0.60`, clipped to `[0, 1]`, with quick preset chips like `Low 20%`, `Medium 45%`, `Heavy 75%`).
   - **Noise Type Selector:** `Gaussian`, `Salt & Pepper`, or `Both`.
   - **Regenerate Noise Button:** Re-rolls the random noise pattern with a new seed so users can test robustness on the same digit.
   - Show the exact applied **Noisy Input MSE** right beside the controls.
4. **Side-by-Side Visual Comparison Cards:**
   - **Card 1 — Clean Original (`28×28`)**
   - **Card 2 — Noisy Input (`28×28`)** with a subtle pill badge showing applied noise level (e.g., `Noise: 45%`).
   - **Card 3 — Denoised Output (`28×28`)** with a **prominent emerald badge directly on the final image card showing the Noise Reduction Percentage** (e.g., `↓ 78.4% Noise Reduced`), plus a PNG download button.
   - **Card 4 — Residual Error Heatmap (`|Clean − Denoised|`)** with a compact colorbar.
5. **Quantitative KPI Metrics Row:**
   - **Noise Reduced (%)** (large primary highlight card with green/amber status indicator and subtle progress bar).
   - **MSE Improvement** (showing `Noisy MSE → Denoised MSE`).
   - **PSNR (dB)** gain (`Before → After`).
   - **MAE** & **Inference Latency (ms)**.

# Exact Noise Reduction Calculation (`src/metrics.py`)
Compute the noise reduction percentage cleanly and honestly with edge-case protection:
```python
mse_noisy = float(np.mean((clean - noisy) ** 2))
mse_denoised = float(np.mean((clean - denoised) ** 2))

if mse_noisy < 1e-8:
    noise_reduction_pct = None  # UI displays "N/A (Add noise)"
else:
    noise_reduction_pct = (1.0 - (mse_denoised / mse_noisy)) * 100.0
