"""MNIST Convolutional Denoising Autoencoder — Modern Dark-Mode Streamlit App."""

from __future__ import annotations

import hashlib
import inspect
import numpy as np
from PIL import Image
import streamlit as st

# Also defer st_canvas import inside Draw Digit or guard lazily because
# streamlit-drawable-canvas >= 0.12 registers a Streamlit v2 component at
# import time, which requires an active Streamlit runtime.
def _get_st_canvas():
    """Lazily import st_canvas inside an active Streamlit runtime."""
    try:
        import streamlit.elements.image as _st_image
        from streamlit.elements.lib import image_utils as _st_image_utils

        if not hasattr(_st_image, "image_to_url") and hasattr(_st_image_utils, "image_to_url"):
            _st_image.image_to_url = _st_image_utils.image_to_url
    except Exception:
        pass
    from streamlit_drawable_canvas import st_canvas as _canvas_fn

    return _canvas_fn

from src.metrics import compute_metrics
from src.model_loader import ModelMetadata, denoise_image, load_autoencoder
from src.preprocessing import (
    add_noise,
    png_bytes_to_data_uri,
    preprocess_canvas,
    preprocess_upload,
    render_heatmap_png_bytes,
    render_pixelated_png_bytes,
    suggest_invert,
)
from src.samples import load_sample_digits
from src.styles import (
    build_global_css,
    render_architecture_html,
    render_comparison_grid_html,
    render_header_html,
    render_kpi_row_html,
    render_noise_readout_html,
)


st.set_page_config(
    page_title="MNIST Denoising Studio",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

NOISE_PRESETS: tuple[tuple[str, int], ...] = (
    ("Clean 0%", 0),
    ("Low 20%", 20),
    ("Medium 45%", 45),
    ("Heavy 75%", 75),
)
INPUT_TABS: tuple[str, ...] = ("Draw Digit", "Upload Image", "Sample Digits")
NOISE_TYPES: tuple[str, ...] = ("Gaussian", "Salt & Pepper", "Both")


@st.cache_resource(show_spinner="Loading trained autoencoder model...")
def get_model_bundle() -> tuple[object, ModelMetadata]:
    """Load and cache the trained Keras autoencoder and its inspected metadata."""
    return load_autoencoder()


@st.cache_data(show_spinner=False)
def get_sample_digits() -> tuple[dict[int, np.ndarray], str]:
    """Load and cache the 10 built-in MNIST sample digits (0-9)."""
    return load_sample_digits()


def _init_state() -> None:
    """Initialize Streamlit session state defaults once per session."""
    defaults = {
        "input_tab": "Sample Digits",
        "selected_sample": 7,
        "noise_level": 45,
        "noise_type": "Gaussian",
        "noise_seed": 42,
        "canvas_key": 0,
        "canvas_brush_width": 20,
        "canvas_auto_center": True,
        "upload_auto_center": False,
        "upload_invert": False,
        "last_upload_hash": None,
        "upload_auto_inverted_notice": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _set_input_tab(tab_name: str) -> None:
    st.session_state["input_tab"] = tab_name


def _set_sample_digit(digit: int) -> None:
    st.session_state["selected_sample"] = int(digit)


def _set_noise_level(level: int) -> None:
    st.session_state["noise_level"] = int(level)


def _regenerate_seed() -> None:
    rng = np.random.default_rng()
    new_seed = int(rng.integers(1, 99999))
    if new_seed == st.session_state["noise_seed"]:
        new_seed = (new_seed % 99998) + 1
    st.session_state["noise_seed"] = new_seed


def _clear_canvas() -> None:
    st.session_state["canvas_key"] += 1


def _render_input_panel(
    sample_digits: dict[int, np.ndarray],
    samples_source: str,
) -> tuple[np.ndarray, str, str, bool]:
    """Render the 3-mode interactive input panel and return (clean_28, badge, slug, is_empty)."""
    with st.container(border=True):
        st.markdown(
            '<div class="ae-section-label">'
            '<span class="ae-section-title">Input Digit</span>'
            '<span class="ae-section-hint">Choose source · Live 28×28 pipeline</span>'
            "</div>",
            unsafe_allow_html=True,
        )

        tab_cols = st.columns([1, 1, 1, 3.2], gap="small")
        for idx, tab_name in enumerate(INPUT_TABS):
            is_active = st.session_state["input_tab"] == tab_name
            tab_cols[idx].button(
                tab_name,
                key=f"tab_btn_{idx}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
                on_click=_set_input_tab,
                args=(tab_name,),
            )

        active_tab = st.session_state["input_tab"]

        if active_tab == "Draw Digit":
            try:
                st_canvas = _get_st_canvas()
            except Exception as exc:
                st.error(
                    "Unable to load `streamlit-drawable-canvas` in this environment. "
                    f"Details: {exc}"
                )
                fallback = sample_digits[int(st.session_state["selected_sample"])]
                return fallback, f"Sample #{st.session_state['selected_sample']}", "sample", False

            draw_col, opts_col = st.columns([1.05, 1.35], gap="large")
            with draw_col:
                st.markdown(
                    '<div class="ae-canvas-label">280×280 White-on-Black Canvas</div>',
                    unsafe_allow_html=True,
                )
                canvas_params = inspect.signature(st_canvas).parameters
                canvas_kwargs = {
                    "fill_color": "rgba(255, 255, 255, 0.0)",
                    "stroke_width": int(st.session_state["canvas_brush_width"]),
                    "stroke_color": "#FFFFFF",
                    "background_color": "#000000",
                    "update_streamlit": True,
                    "height": 280,
                    "width": 280,
                    "drawing_mode": "freedraw",
                    "key": f"digit_canvas_{st.session_state['canvas_key']}",
                }
                if "return_image_data" in canvas_params:
                    canvas_kwargs["return_image_data"] = True
                if "display_toolbar" in canvas_params:
                    canvas_kwargs["display_toolbar"] = False
                canvas_result = st_canvas(**canvas_kwargs)
            with opts_col:
                st.slider(
                    "Brush Width (px)",
                    min_value=8,
                    max_value=36,
                    step=2,
                    key="canvas_brush_width",
                    help="20 px on the 280×280 canvas closely matches MNIST stroke thickness.",
                )
                st.toggle(
                    "Auto-center digit (MNIST style)",
                    key="canvas_auto_center",
                    help="Crops tight bounding box, fits into 20×20, and centers mass inside 28×28.",
                )
                st.button("Clear Canvas", on_click=_clear_canvas, use_container_width=False)
                st.markdown(
                    '<div class="ae-inline-hint">'
                    "Draw a bold white digit (0–9) on the black canvas. Changes denoise automatically."
                    "</div>",
                    unsafe_allow_html=True,
                )

            raw_rgba = canvas_result.image_data if canvas_result is not None else None
            clean = preprocess_canvas(
                raw_rgba,
                auto_center=bool(st.session_state["canvas_auto_center"]),
            )
            is_empty = float(np.max(clean)) < 0.05
            if is_empty:
                st.caption("Canvas is blank — draw a digit above to run denoising on your sketch.")
            return clean, "Canvas", "canvas", is_empty

        if active_tab == "Upload Image":
            up_col, opt_col = st.columns([1.4, 1.0], gap="large")
            with up_col:
                uploaded = st.file_uploader(
                    "Upload a digit image (.png, .jpg, .jpeg, .webp)",
                    type=["png", "jpg", "jpeg", "webp"],
                    label_visibility="collapsed",
                )
            with opt_col:
                st.toggle(
                    "Invert colors (dark ink on light bg)",
                    key="upload_invert",
                    help="MNIST digits are white strokes on black backgrounds.",
                )
                st.toggle(
                    "Auto-center digit (MNIST style)",
                    key="upload_auto_center",
                    help="Optionally crop and center-of-mass align the uploaded digit.",
                )

            if uploaded is None:
                st.session_state["last_upload_hash"] = None
                st.session_state["upload_auto_inverted_notice"] = False
                st.markdown(
                    '<div class="ae-inline-hint">'
                    "Upload any PNG, JPG, JPEG, or WebP digit image. Automatic grayscale conversion "
                    "and background polarity detection are enabled."
                    "</div>",
                    unsafe_allow_html=True,
                )
                fallback = sample_digits[int(st.session_state["selected_sample"])]
                return fallback, f"Sample #{st.session_state['selected_sample']}", "sample", False

            raw_bytes = uploaded.getvalue()
            file_hash = hashlib.md5(raw_bytes).hexdigest()
            pil_img = Image.open(uploaded)

            if st.session_state["last_upload_hash"] != file_hash:
                st.session_state["last_upload_hash"] = file_hash
                likely_light_bg = suggest_invert(pil_img)
                st.session_state["upload_invert"] = likely_light_bg
                st.session_state["upload_auto_inverted_notice"] = likely_light_bg

            if st.session_state["upload_auto_inverted_notice"]:
                st.caption(
                    f"Loaded `{uploaded.name}` — light background detected, color invert enabled automatically."
                )
            else:
                st.caption(f"Loaded `{uploaded.name}` ({pil_img.width}×{pil_img.height}px → grayscale 28×28).")

            clean = preprocess_upload(
                pil_img,
                invert=bool(st.session_state["upload_invert"]),
                auto_center=bool(st.session_state["upload_auto_center"]),
            )
            return clean, "Upload", "upload", float(np.max(clean)) < 0.05

        # Sample Digits tab (0-9 quick-select strip)
        selected = int(st.session_state["selected_sample"])
        strip_cols = st.columns(10, gap="small")
        for digit in range(10):
            thumb_uri = png_bytes_to_data_uri(
                render_pixelated_png_bytes(sample_digits[digit], size=112)
            )
            is_selected = digit == selected
            active_cls = "active" if is_selected else ""
            with strip_cols[digit]:
                st.markdown(
                    f'<div class="ae-sample-thumb {active_cls}">'
                    f'<img src="{thumb_uri}" alt="Sample digit {digit}"/>'
                    "</div>",
                    unsafe_allow_html=True,
                )
                st.button(
                    str(digit),
                    key=f"sample_btn_{digit}",
                    use_container_width=True,
                    type="primary" if is_selected else "secondary",
                    on_click=_set_sample_digit,
                    args=(digit,),
                )

        if samples_source == "mnist_test":
            st.caption(f"Showing built-in MNIST test digit **#{selected}** — click any tile above to switch instantly.")
        else:
            st.caption(f"Showing built-in sample digit **#{selected}** — click any tile above to switch instantly.")

        return sample_digits[selected], f"Sample #{selected}", f"digit_{selected}", False


def _render_noise_controls(clean: np.ndarray) -> tuple[object, float]:
    """Render always-visible live noise controls and return (NoiseResult, mse_noisy)."""
    with st.container(border=True):
        st.markdown(
            '<div class="ae-section-label">'
            '<span class="ae-section-title">Noise Controls</span>'
            '<span class="ae-section-hint">0%–100% slider maps Gaussian σ = 0.00 → 0.60 (50% = σ 0.30 training noise)</span>'
            "</div>",
            unsafe_allow_html=True,
        )

        ctrl_col, readout_col = st.columns([2.75, 1.0], gap="large")
        with ctrl_col:
            st.slider(
                "Noise Level",
                min_value=0,
                max_value=100,
                step=1,
                format="%d%%",
                key="noise_level",
            )

            preset_cols = st.columns([1, 1, 1, 1, 1.65, 1.2], gap="small")
            for idx, (label, level) in enumerate(NOISE_PRESETS):
                is_active = int(st.session_state["noise_level"]) == level
                preset_cols[idx].button(
                    label,
                    key=f"preset_{level}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary",
                    on_click=_set_noise_level,
                    args=(level,),
                )

            with preset_cols[4]:
                st.selectbox(
                    "Noise Type",
                    options=NOISE_TYPES,
                    key="noise_type",
                    label_visibility="collapsed",
                )

            with preset_cols[5]:
                st.button(
                    "↻ Regenerate",
                    key="regen_noise_btn",
                    use_container_width=True,
                    on_click=_regenerate_seed,
                    help="Re-roll the random noise pattern with a fresh seed on the same digit.",
                )

        noise_result = add_noise(
            clean_2d=clean,
            noise_pct=float(st.session_state["noise_level"]),
            noise_type=st.session_state["noise_type"],
            seed=int(st.session_state["noise_seed"]),
        )
        mse_noisy = float(np.mean((clean - noise_result.image) ** 2))

        with readout_col:
            st.markdown(
                render_noise_readout_html(noise_result, mse_noisy),
                unsafe_allow_html=True,
            )

    return noise_result, mse_noisy


def main() -> None:
    """Application entrypoint."""
    st.markdown(build_global_css(), unsafe_allow_html=True)
    _init_state()

    try:
        model, metadata = get_model_bundle()
    except Exception as exc:
        st.error(f"Failed to load the trained autoencoder model: {exc}")
        st.stop()

    sample_digits, samples_source = get_sample_digits()

    # 1. Header Bar
    st.markdown(render_header_html(metadata), unsafe_allow_html=True)

    # 2. Input Panel (3 Tabs)
    clean_28, source_badge, source_slug, _ = _render_input_panel(sample_digits, samples_source)

    # 3. Interactive Noise Level Controls (Always Visible & Live-Updating)
    noise_result, _ = _render_noise_controls(clean_28)

    # Run cached model inference (always clipped to [0, 1])
    denoised_28, latency_ms, _ = denoise_image(model, noise_result.image)

    # Exact metrics calculation (src/metrics.py)
    metrics = compute_metrics(
        clean=clean_28,
        noisy=noise_result.image,
        denoised=denoised_28,
        latency_ms=latency_ms,
    )

    # Render crisp pixelated base64 PNGs for the 4 comparison cards
    clean_uri = png_bytes_to_data_uri(render_pixelated_png_bytes(clean_28, size=280))
    noisy_uri = png_bytes_to_data_uri(render_pixelated_png_bytes(noise_result.image, size=280))
    denoised_png_280 = render_pixelated_png_bytes(denoised_28, size=280)
    denoised_uri = png_bytes_to_data_uri(denoised_png_280)
    heatmap_bytes, heatmap_vmax = render_heatmap_png_bytes(metrics.residual_map, size=280)
    heatmap_uri = png_bytes_to_data_uri(heatmap_bytes)

    # 4. Side-by-Side Visual Comparison Cards
    st.markdown(
        '<div class="ae-section-label" style="margin-top: 0.9rem;">'
        '<span class="ae-section-title">Visual Restoration Pipeline</span>'
        '<span class="ae-section-hint">Nearest-neighbor 28×28 upscaling</span>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        render_comparison_grid_html(
            clean_uri=clean_uri,
            noisy_uri=noisy_uri,
            denoised_uri=denoised_uri,
            heatmap_uri=heatmap_uri,
            source_badge=source_badge,
            noise_pct=noise_result.noise_pct,
            noise_param_label=noise_result.summary_label,
            metrics=metrics,
            heatmap_vmax=heatmap_vmax,
        ),
        unsafe_allow_html=True,
    )

    # Download button aligned cleanly directly under Card 3 (Denoised Output)
    dl_cols = st.columns([1, 1, 1, 1], gap="medium")
    with dl_cols[2]:
        pct_tag = int(round(noise_result.noise_pct))
        st.download_button(
            label="↓ Download Denoised PNG",
            data=denoised_png_280,
            file_name=f"mnist_denoised_{source_slug}_{pct_tag}pct.png",
            mime="image/png",
            use_container_width=True,
        )

    # 5. Quantitative KPI Metrics Row
    st.markdown(
        '<div class="ae-section-label" style="margin-top: 0.55rem;">'
        '<span class="ae-section-title">Quantitative Metrics</span>'
        '<span class="ae-section-hint">Computed against Clean Original (float32 [0, 1])</span>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(render_kpi_row_html(metrics), unsafe_allow_html=True)

    # Collapsible Architecture & Preprocessing Parity Inspector
    with st.expander("Model Architecture & Preprocessing Parity", expanded=False):
        st.markdown(render_architecture_html(metadata), unsafe_allow_html=True)

    st.markdown(
        f'<div class="ae-footer-note">'
        f"Loaded from {metadata.filename} · {metadata.total_params:,} trainable params · "
        f"No retraining performed · Seed #{noise_result.seed}"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

