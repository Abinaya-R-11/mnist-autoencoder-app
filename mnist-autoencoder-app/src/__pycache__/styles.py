"""Linear/Vercel-inspired dark-mode design system and HTML component renderers."""

from __future__ import annotations

import html
import math
from typing import TYPE_CHECKING

from src.metrics import DenoisingMetrics, format_noise_reduction, format_psnr

if TYPE_CHECKING:
    from src.model_loader import ModelMetadata
    from src.preprocessing import NoiseResult


def _compact_html(raw: str) -> str:
    """Strip leading indentation so Streamlit Markdown never parses HTML as code blocks."""
    return "\n".join(line.strip() for line in raw.splitlines() if line.strip())


def build_global_css() -> str:
    """Return scoped dark-mode CSS matching the Linear/Vercel AI studio aesthetic."""
    return _compact_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

        :root {
            --bg-canvas: #0B0F19;
            --bg-surface: #111827;
            --bg-elevated: #161F31;
            --border-subtle: rgba(255, 255, 255, 0.08);
            --border-strong: rgba(255, 255, 255, 0.14);
            --text-primary: #F9FAFB;
            --text-secondary: #9CA3AF;
            --text-muted: #6B7280;
            --accent-indigo: #6366F1;
            --accent-indigo-soft: rgba(99, 102, 241, 0.16);
            --accent-cyan: #22D3EE;
            --accent-emerald: #10B981;
            --accent-amber: #F59E0B;
            --accent-rose: #F43F5E;
            --radius-card: 14px;
            --font-ui: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
        }

        html, body, [class*="css"], .stApp {
            font-family: var(--font-ui);
            color: var(--text-primary);
            background-color: var(--bg-canvas);
        }

        .stApp {
            background:
                radial-gradient(960px 380px at 50% -110px, rgba(99, 102, 241, 0.14), transparent 70%),
                radial-gradient(640px 260px at 88% 0%, rgba(34, 211, 238, 0.06), transparent 65%),
                var(--bg-canvas);
        }

        /* Hide default Streamlit chrome */
        #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {
            display: none !important;
            visibility: hidden !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
            height: 0 !important;
            min-height: 0 !important;
            padding: 0 !important;
        }

        .block-container {
            max-width: 1260px !important;
            padding-top: 1.35rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 1.25rem !important;
            padding-right: 1.25rem !important;
        }

        /* Header bar */
        .ae-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1.25rem;
            padding: 1.05rem 1.3rem;
            margin-bottom: 1.15rem;
            background: linear-gradient(180deg, rgba(22, 31, 49, 0.85) 0%, rgba(17, 24, 39, 0.92) 100%);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-card);
            box-shadow: 0 1px 0 rgba(255,255,255,0.04) inset, 0 16px 40px -24px rgba(0,0,0,0.8);
            flex-wrap: wrap;
        }
        .ae-brand {
            display: flex;
            align-items: center;
            gap: 0.9rem;
            min-width: 240px;
        }
        .ae-logo {
            width: 42px;
            height: 42px;
            border-radius: 11px;
            background: linear-gradient(135deg, rgba(99,102,241,0.28), rgba(34,211,238,0.16));
            border: 1px solid rgba(99, 102, 241, 0.45);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 0 22px -6px rgba(99,102,241,0.65);
        }
        .ae-header h1.ae-title {
            margin: 0 !important;
            padding: 0 !important;
            font-size: 1.32rem !important;
            font-weight: 700 !important;
            letter-spacing: -0.025em !important;
            color: var(--text-primary) !important;
            line-height: 1.2 !important;
        }
        .ae-header h1.ae-title a,
        .ae-header [data-testid="stHeaderActionElements"] {
            display: none !important;
        }
        .ae-subtitle {
            margin: 0.18rem 0 0 0 !important;
            font-size: 0.82rem !important;
            color: var(--text-secondary) !important;
            line-height: 1.35 !important;
        }
        @media (max-width: 540px) {
            .ae-header {
                padding: 0.9rem 1rem;
                gap: 0.75rem;
            }
            .ae-brand {
                min-width: 0;
            }
            .ae-header h1.ae-title {
                font-size: 1.12rem !important;
            }
            .ae-section-hint {
                display: none;
            }
        }
        .ae-meta-group {
            display: flex;
            align-items: center;
            gap: 0.48rem;
            flex-wrap: wrap;
        }
        .ae-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.36rem;
            padding: 0.32rem 0.65rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.035);
            border: 1px solid var(--border-subtle);
            font-family: var(--font-mono);
            font-size: 0.72rem;
            font-weight: 500;
            color: #D1D5DB;
            white-space: nowrap;
        }
        .ae-badge-dot {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: var(--accent-indigo);
            box-shadow: 0 0 8px var(--accent-indigo);
        }
        .ae-badge-dot.cyan {
            background: var(--accent-cyan);
            box-shadow: 0 0 8px var(--accent-cyan);
        }
        .ae-badge-dot.emerald {
            background: var(--accent-emerald);
            box-shadow: 0 0 8px var(--accent-emerald);
        }

        /* Section labels */
        .ae-section-label {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            flex-wrap: wrap;
            margin: 0.1rem 0 0.55rem 0;
        }
        .ae-section-title {
            font-size: 0.73rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: var(--text-secondary);
        }
        .ae-section-hint {
            font-family: var(--font-mono);
            font-size: 0.72rem;
            color: var(--text-muted);
        }

        /* Surface containers created via st.container(border=True) */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--bg-surface) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: var(--radius-card) !important;
            padding: 1rem 1.15rem !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] > div {
            gap: 0.65rem;
        }

        /* Tabs styling */
        div[data-testid="stTabs"] [data-baseweb="tab-list"] {
            gap: 0.35rem;
            background: rgba(11, 15, 25, 0.75);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            padding: 0.25rem;
            margin-bottom: 0.75rem;
            width: fit-content;
            max-width: 100%;
            flex-wrap: wrap;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            height: 2.05rem;
            padding: 0 0.9rem;
            border-radius: 7px;
            font-family: var(--font-ui);
            font-size: 0.82rem;
            font-weight: 500;
            color: var(--text-secondary);
            background: transparent;
            border: none;
            transition: all 0.16s ease;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
            color: var(--text-primary);
            background: rgba(255, 255, 255, 0.04);
        }
        div[data-testid="stTabs"] button[aria-selected="true"] {
            color: #FFFFFF !important;
            background: var(--accent-indigo) !important;
            box-shadow: 0 2px 10px -2px rgba(99, 102, 241, 0.6);
        }
        div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
        div[data-testid="stTabs"] [data-baseweb="tab-border"] {
            display: none !important;
        }

        /* Buttons */
        div.stButton > button,
        div.stDownloadButton > button {
            border-radius: 9px !important;
            border: 1px solid var(--border-strong) !important;
            background: rgba(255, 255, 255, 0.035) !important;
            color: var(--text-primary) !important;
            font-family: var(--font-ui) !important;
            font-size: 0.8rem !important;
            font-weight: 500 !important;
            padding: 0.42rem 0.75rem !important;
            min-height: 2.2rem !important;
            transition: all 0.15s ease !important;
        }
        div.stButton > button:hover,
        div.stDownloadButton > button:hover {
            border-color: rgba(99, 102, 241, 0.65) !important;
            background: rgba(99, 102, 241, 0.14) !important;
            color: #FFFFFF !important;
        }
        div.stButton > button[kind="primary"],
        div.stDownloadButton > button[kind="primary"] {
            background: var(--accent-indigo) !important;
            border-color: var(--accent-indigo) !important;
            color: #FFFFFF !important;
            box-shadow: 0 4px 16px -4px rgba(99, 102, 241, 0.65);
        }
        div.stButton > button[kind="primary"]:hover {
            background: #5558E6 !important;
            border-color: #818CF8 !important;
        }

        /* Regenerate Noise button — explicit dark theme contrast */
        div.st-key-regen_noise_btn button {
            background: #111827 !important;
            color: #F9FAFB !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 9px !important;
        }
        div.st-key-regen_noise_btn button p,
        div.st-key-regen_noise_btn button span {
            color: #F9FAFB !important;
        }
        div.st-key-regen_noise_btn button:hover {
            background: #161F31 !important;
            border-color: rgba(99, 102, 241, 0.65) !important;
            color: #F9FAFB !important;
        }

        /* Noise Type selectbox (Gaussian dropdown) — supports React Aria (1.65+) & BaseWeb */
        div.st-key-noise_type div.react-aria-ComboBox div[role="group"],
        div[data-testid="stSelectbox"] div.react-aria-ComboBox div[role="group"],
        div.st-key-noise_type div[data-baseweb="select"] > div,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
            background-color: #111827 !important;
            color: #F9FAFB !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 9px !important;
            min-height: 2.2rem !important;
            height: 2.2rem !important;
            transition: border-color 0.15s ease, background-color 0.15s ease !important;
        }
        div.st-key-noise_type div.react-aria-ComboBox div[role="group"]:hover,
        div[data-testid="stSelectbox"] div.react-aria-ComboBox div[role="group"]:hover,
        div.st-key-noise_type div[data-baseweb="select"] > div:hover,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:hover {
            border-color: rgba(99, 102, 241, 0.65) !important;
            background-color: #161F31 !important;
        }
        div.st-key-noise_type div.react-aria-ComboBox div[role="group"]:focus-within,
        div[data-testid="stSelectbox"] div.react-aria-ComboBox div[role="group"]:focus-within,
        div.st-key-noise_type div[data-baseweb="select"] > div:focus-within,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within {
            border-color: #6366F1 !important;
            box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.28) !important;
        }
        div.st-key-noise_type input[role="combobox"],
        div[data-testid="stSelectbox"] input[role="combobox"],
        div.st-key-noise_type div[data-baseweb="select"] span,
        div.st-key-noise_type div[data-baseweb="select"] input,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] span,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] input {
            background-color: transparent !important;
            color: #F9FAFB !important;
            -webkit-text-fill-color: #F9FAFB !important;
            font-size: 0.8rem !important;
            font-weight: 500 !important;
        }
        div.st-key-noise_type button[aria-haspopup="listbox"],
        div[data-testid="stSelectbox"] button[aria-haspopup="listbox"] {
            background-color: transparent !important;
            border: none !important;
            color: #F9FAFB !important;
        }
        div.st-key-noise_type button[aria-haspopup="listbox"] svg,
        div[data-testid="stSelectbox"] button[aria-haspopup="listbox"] svg,
        div.st-key-noise_type div[data-baseweb="select"] svg,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] svg {
            fill: #F9FAFB !important;
            color: #F9FAFB !important;
        }
        div[data-testid="stSelectboxVirtualDropdown"],
        div[data-baseweb="popover"],
        div[data-baseweb="popover"] > div,
        div[data-baseweb="popover"] ul[role="listbox"] {
            background-color: #111827 !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 10px !important;
            color: #F9FAFB !important;
        }
        div[data-testid="stSelectboxVirtualDropdown"] div[role="option"],
        div[data-baseweb="popover"] li[role="option"] {
            background-color: #111827 !important;
            color: #F9FAFB !important;
            font-size: 0.8rem !important;
        }
        div[data-testid="stSelectboxVirtualDropdown"] div[role="option"]:hover,
        div[data-testid="stSelectboxVirtualDropdown"] div[role="option"][aria-selected="true"],
        div[data-testid="stSelectboxVirtualDropdown"] div[role="option"][data-focused="true"],
        div[data-baseweb="popover"] li[role="option"]:hover,
        div[data-baseweb="popover"] li[aria-selected="true"] {
            background-color: rgba(99, 102, 241, 0.22) !important;
            color: #F9FAFB !important;
        }

        /* Sliders */
        div[data-testid="stSlider"] label p {
            font-size: 0.8rem !important;
            font-weight: 500 !important;
            color: #D1D5DB !important;
        }
        div[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
            background: var(--accent-indigo) !important;
            border: 2px solid #E0E7FF !important;
            box-shadow: 0 0 0 4px rgba(99, 102, 241, 0.2) !important;
        }

        /* Segmented control & Radio */
        div[data-testid="stSegmentedControl"] button,
        div[data-testid="stRadio"] label {
            font-size: 0.8rem !important;
            font-family: var(--font-ui) !important;
        }
        div[data-testid="stRadio"] div[role="radiogroup"] {
            gap: 0.4rem;
            flex-wrap: wrap;
        }

        /* File uploader */
        div[data-testid="stFileUploaderDropzone"] {
            background: rgba(11, 15, 25, 0.6) !important;
            border: 1px dashed rgba(255, 255, 255, 0.18) !important;
            border-radius: 12px !important;
            padding: 1rem !important;
        }
        div[data-testid="stFileUploaderDropzone"]:hover {
            border-color: rgba(99, 102, 241, 0.65) !important;
            background: rgba(99, 102, 241, 0.06) !important;
        }

        /* Drawable canvas frame (never constrain stBidiComponentIsolated height/overflow) */
        iframe[title*="streamlit_drawable_canvas"] {
            border-radius: 12px !important;
            border: 1px solid rgba(99, 102, 241, 0.55) !important;
            background: #000000 !important;
            box-shadow: 0 0 0 1px rgba(255, 255, 255, 0.06), 0 0 28px -12px rgba(99, 102, 241, 0.60) !important;
        }
        div[class*="st-key-digit_canvas_"] {
            display: inline-block !important;
            width: 282px !important;
            min-height: 282px !important;
            border-radius: 12px !important;
            border: 1px solid rgba(99, 102, 241, 0.55) !important;
            background: #000000 !important;
            box-shadow: 0 0 0 1px rgba(255, 255, 255, 0.06), 0 0 28px -12px rgba(99, 102, 241, 0.60) !important;
            padding: 0 !important;
            box-sizing: border-box !important;
        }
        .ae-canvas-label {
            font-family: var(--font-mono);
            font-size: 0.7rem;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 2.15rem;
        }

        /* Live noise readout card */
        .ae-noise-readout {
            background: rgba(11, 15, 25, 0.85);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 0.85rem 1rem;
            display: flex;
            flex-direction: column;
            gap: 0.25rem;
            height: 100%;
            justify-content: center;
        }
        .ae-readout-label {
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--text-muted);
        }
        .ae-readout-value {
            font-family: var(--font-mono);
            font-size: 1.48rem;
            font-weight: 700;
            color: var(--accent-cyan);
            letter-spacing: -0.02em;
            line-height: 1.15;
        }
        .ae-readout-sub {
            font-family: var(--font-mono);
            font-size: 0.72rem;
            color: var(--text-secondary);
        }

        /* Sample digit preview image */
        .ae-sample-thumb {
            width: 100%;
            aspect-ratio: 1 / 1;
            border-radius: 8px;
            border: 1px solid var(--border-subtle);
            background: #000000;
            overflow: hidden;
            margin-bottom: 0.3rem;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .ae-sample-thumb.active {
            border-color: var(--accent-indigo);
            box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.38), 0 0 18px -6px rgba(99, 102, 241, 0.75);
        }
        .ae-sample-thumb img {
            width: 100%;
            height: 100%;
            image-rendering: pixelated;
            image-rendering: crisp-edges;
            display: block;
        }
        @media (max-width: 640px) {
            div[data-testid="stHorizontalBlock"]:has(.ae-sample-thumb) {
                display: grid !important;
                grid-template-columns: repeat(5, minmax(0, 1fr)) !important;
                gap: 0.4rem !important;
            }
            div[data-testid="stHorizontalBlock"]:has(.ae-sample-thumb) > div[data-testid="stColumn"] {
                width: 100% !important;
                min-width: 0 !important;
                flex: unset !important;
            }
        }

        /* 4-card visual comparison grid */
        .ae-comp-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.95rem;
            margin-top: 0.25rem;
            margin-bottom: 0.65rem;
        }
        @media (max-width: 980px) {
            .ae-comp-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        @media (max-width: 540px) {
            .ae-comp-grid {
                grid-template-columns: 1fr;
            }
        }
        .ae-img-card {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-card);
            padding: 0.85rem;
            display: flex;
            flex-direction: column;
            gap: 0.62rem;
            transition: border-color 0.18s ease, transform 0.18s ease;
            position: relative;
        }
        .ae-img-card:hover {
            border-color: var(--border-strong);
        }
        .ae-img-card.featured {
            border-color: rgba(16, 185, 129, 0.42);
            background: linear-gradient(180deg, rgba(16, 185, 129, 0.06) 0%, var(--bg-surface) 44%);
            box-shadow: 0 0 36px -18px rgba(16, 185, 129, 0.55);
        }
        .ae-img-card.featured-amber {
            border-color: rgba(245, 158, 11, 0.45);
            background: linear-gradient(180deg, rgba(245, 158, 11, 0.06) 0%, var(--bg-surface) 44%);
        }
        .ae-img-card.featured-neutral {
            border-color: rgba(99, 102, 241, 0.32);
        }
        .ae-card-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
        }
        .ae-card-step {
            font-family: var(--font-mono);
            font-size: 0.66rem;
            font-weight: 600;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.08em;
        }
        .ae-card-title {
            font-size: 0.88rem;
            font-weight: 600;
            color: var(--text-primary);
            margin: 0.1rem 0 0 0;
        }
        .ae-card-dim {
            font-family: var(--font-mono);
            font-size: 0.69rem;
            color: var(--text-muted);
            padding: 0.15rem 0.42rem;
            border-radius: 6px;
            background: rgba(255, 255, 255, 0.035);
            border: 1px solid var(--border-subtle);
            white-space: nowrap;
        }
        .ae-img-stage {
            position: relative;
            width: 100%;
            aspect-ratio: 1 / 1;
            border-radius: 10px;
            overflow: hidden;
            background: #000000;
            border: 1px solid rgba(255, 255, 255, 0.08);
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .ae-img-stage img {
            width: 100%;
            height: 100%;
            object-fit: contain;
            image-rendering: pixelated;
            image-rendering: crisp-edges;
            display: block;
        }
        .ae-pill {
            position: absolute;
            top: 0.55rem;
            left: 0.55rem;
            padding: 0.24rem 0.55rem;
            border-radius: 999px;
            font-family: var(--font-mono);
            font-size: 0.68rem;
            font-weight: 600;
            backdrop-filter: blur(8px);
            -webkit-backdrop-filter: blur(8px);
            border: 1px solid rgba(255, 255, 255, 0.16);
            background: rgba(11, 15, 25, 0.78);
            color: #E5E7EB;
            letter-spacing: -0.01em;
            z-index: 2;
        }
        .ae-pill.cyan {
            color: #67E8F9;
            border-color: rgba(34, 211, 238, 0.42);
            background: rgba(8, 25, 36, 0.84);
        }
        .ae-pill.amber {
            color: #FCD34D;
            border-color: rgba(245, 158, 11, 0.45);
            background: rgba(36, 22, 6, 0.86);
        }
        .ae-reduction-overlay {
            position: absolute;
            bottom: 0.6rem;
            left: 50%;
            transform: translateX(-50%);
            padding: 0.36rem 0.78rem;
            border-radius: 999px;
            font-family: var(--font-mono);
            font-size: 0.75rem;
            font-weight: 700;
            white-space: nowrap;
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            box-shadow: 0 8px 24px -6px rgba(0, 0, 0, 0.85);
            z-index: 3;
            letter-spacing: -0.01em;
        }
        .ae-reduction-overlay.good {
            background: rgba(6, 78, 59, 0.90);
            border: 1px solid rgba(16, 185, 129, 0.72);
            color: #6EE7B7;
            box-shadow: 0 0 22px -6px rgba(16, 185, 129, 0.75), 0 8px 20px rgba(0,0,0,0.6);
        }
        .ae-reduction-overlay.warn {
            background: rgba(120, 53, 15, 0.90);
            border: 1px solid rgba(245, 158, 11, 0.7);
            color: #FDE68A;
        }
        .ae-reduction-overlay.neutral {
            background: rgba(17, 24, 39, 0.90);
            border: 1px solid rgba(255, 255, 255, 0.2);
            color: #D1D5DB;
        }
        .ae-card-foot {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-family: var(--font-mono);
            font-size: 0.71rem;
            color: var(--text-secondary);
            min-height: 1.3rem;
        }
        .ae-colorbar-wrap {
            display: flex;
            flex-direction: column;
            gap: 0.2rem;
            width: 100%;
        }
        .ae-colorbar-bar {
            height: 7px;
            width: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #111827 0%, #451A03 20%, #F59E0B 56%, #F43F5E 100%);
            border: 1px solid rgba(255, 255, 255, 0.1);
        }
        .ae-colorbar-ticks {
            display: flex;
            justify-content: space-between;
            font-family: var(--font-mono);
            font-size: 0.65rem;
            color: var(--text-muted);
        }

        /* KPI metrics row */
        .ae-kpi-grid {
            display: grid;
            grid-template-columns: 1.45fr repeat(4, minmax(0, 1fr));
            gap: 0.85rem;
            margin-top: 0.85rem;
            margin-bottom: 1.05rem;
        }
        @media (max-width: 1040px) {
            .ae-kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .ae-kpi-card.hero {
                grid-column: span 2;
            }
        }
        @media (max-width: 540px) {
            .ae-kpi-grid {
                grid-template-columns: 1fr;
            }
            .ae-kpi-card.hero {
                grid-column: span 1;
            }
        }
        .ae-kpi-card {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-card);
            padding: 0.95rem 1.05rem;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            gap: 0.42rem;
            position: relative;
            overflow: hidden;
        }
        .ae-kpi-card.hero {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.11) 0%, rgba(17, 24, 39, 0.95) 55%);
            border-color: rgba(16, 185, 129, 0.36);
        }
        .ae-kpi-card.hero-warn {
            background: linear-gradient(135deg, rgba(245, 158, 11, 0.12) 0%, rgba(17, 24, 39, 0.95) 55%);
            border-color: rgba(245, 158, 11, 0.40);
        }
        .ae-kpi-card.hero-neutral {
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.10) 0%, rgba(17, 24, 39, 0.95) 55%);
            border-color: rgba(99, 102, 241, 0.30);
        }
        .ae-kpi-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.4rem;
        }
        .ae-kpi-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: var(--text-secondary);
        }
        .ae-status-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            font-family: var(--font-mono);
            font-size: 0.65rem;
            font-weight: 600;
            padding: 0.14rem 0.45rem;
            border-radius: 999px;
            background: rgba(16, 185, 129, 0.15);
            color: #6EE7B7;
            border: 1px solid rgba(16, 185, 129, 0.35);
        }
        .ae-status-chip.warn {
            background: rgba(245, 158, 11, 0.15);
            color: #FCD34D;
            border-color: rgba(245, 158, 11, 0.38);
        }
        .ae-status-chip.neutral {
            background: rgba(255, 255, 255, 0.06);
            color: #9CA3AF;
            border-color: rgba(255, 255, 255, 0.14);
        }
        .ae-status-chip.cyan {
            background: rgba(34, 211, 238, 0.12);
            color: #67E8F9;
            border-color: rgba(34, 211, 238, 0.32);
        }
        .ae-kpi-value {
            font-family: var(--font-mono);
            font-size: 1.55rem;
            font-weight: 700;
            color: var(--text-primary);
            letter-spacing: -0.03em;
            line-height: 1.1;
        }
        .ae-kpi-value.hero-num {
            font-size: 1.85rem;
            color: #34D399;
        }
        .ae-kpi-value.hero-num.warn {
            color: #FBBF24;
        }
        .ae-kpi-value.hero-num.neutral {
            color: #D1D5DB;
            font-size: 1.2rem;
        }
        .ae-kpi-value.cyan {
            color: var(--accent-cyan);
        }
        .ae-kpi-sub {
            font-family: var(--font-mono);
            font-size: 0.72rem;
            color: var(--text-secondary);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .ae-progress-track {
            width: 100%;
            height: 6px;
            background: rgba(255, 255, 255, 0.07);
            border-radius: 999px;
            overflow: hidden;
            margin-top: 0.18rem;
        }
        .ae-progress-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #10B981 0%, #22D3EE 100%);
            transition: width 0.25s ease;
        }
        .ae-progress-fill.warn {
            background: linear-gradient(90deg, #F59E0B 0%, #F43F5E 100%);
        }

        /* Architecture table inside expander */
        .ae-arch-table {
            width: 100%;
            border-collapse: collapse;
            font-family: var(--font-mono);
            font-size: 0.76rem;
            margin-top: 0.4rem;
        }
        .ae-arch-table th {
            text-align: left;
            padding: 0.45rem 0.65rem;
            color: var(--text-muted);
            font-weight: 600;
            border-bottom: 1px solid var(--border-strong);
            font-size: 0.68rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }
        .ae-arch-table td {
            padding: 0.42rem 0.65rem;
            color: #D1D5DB;
            border-bottom: 1px solid rgba(255,255,255,0.045);
        }
        .ae-arch-note {
            font-size: 0.78rem;
            color: var(--text-secondary);
            line-height: 1.5;
            padding: 0.6rem 0.8rem;
            border-radius: 9px;
            background: rgba(99, 102, 241, 0.08);
            border: 1px solid rgba(99, 102, 241, 0.22);
            margin-bottom: 0.6rem;
        }
        .ae-arch-note code {
            font-family: var(--font-mono);
            font-size: 0.74rem;
            color: #A5B4FC;
            background: rgba(0, 0, 0, 0.35);
            padding: 0.08rem 0.3rem;
            border-radius: 4px;
        }

        /* Compact helper caption */
        .ae-inline-hint {
            font-size: 0.78rem;
            color: var(--text-secondary);
            background: rgba(255,255,255,0.03);
            border: 1px solid var(--border-subtle);
            border-radius: 9px;
            padding: 0.5rem 0.75rem;
            margin-top: 0.35rem;
        }
        .ae-footer-note {
            text-align: center;
            font-family: var(--font-mono);
            font-size: 0.7rem;
            color: var(--text-muted);
            margin-top: 1.4rem;
            padding-top: 0.9rem;
            border-top: 1px solid var(--border-subtle);
        }

        div[data-testid="stExpander"] {
            background: var(--bg-surface) !important;
            border: 1px solid var(--border-subtle) !important;
            border-radius: var(--radius-card) !important;
        }
        div[data-testid="stExpander"] summary p {
            font-size: 0.84rem !important;
            font-weight: 500 !important;
            color: #D1D5DB !important;
        }
        </style>
        """
    )


def render_header_html(metadata: ModelMetadata) -> str:
    """Build top studio header bar with dynamic model metadata pills."""
    in_shape = html.escape(str(metadata.input_shape))
    params_str = f"{metadata.total_params:,} Params"
    fw = html.escape(metadata.framework)
    act = html.escape(metadata.final_activation)
    fname = html.escape(metadata.filename)

    return _compact_html(
        f"""
        <div class="ae-header">
            <div class="ae-brand">
                <div class="ae-logo">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <rect x="3" y="3" width="4" height="4" rx="1" fill="#6366F1" fill-opacity="0.45"/>
                        <rect x="10" y="3" width="4" height="4" rx="1" fill="#818CF8"/>
                        <rect x="17" y="3" width="4" height="4" rx="1" fill="#22D3EE" fill-opacity="0.5"/>
                        <rect x="3" y="10" width="4" height="4" rx="1" fill="#818CF8"/>
                        <rect x="10" y="10" width="4" height="4" rx="1" fill="#22D3EE"/>
                        <rect x="17" y="10" width="4" height="4" rx="1" fill="#10B981"/>
                        <rect x="3" y="17" width="4" height="4" rx="1" fill="#6366F1" fill-opacity="0.3"/>
                        <rect x="10" y="17" width="4" height="4" rx="1" fill="#10B981"/>
                        <rect x="17" y="17" width="4" height="4" rx="1" fill="#10B981" fill-opacity="0.45"/>
                    </svg>
                </div>
                <div>
                    <h1 class="ae-title">MNIST Denoising Studio</h1>
                    <p class="ae-subtitle">Self-supervised convolutional autoencoder restoring noisy 28×28 grayscale digits in real time.</p>
                </div>
            </div>
            <div class="ae-meta-group">
                <span class="ae-badge"><span class="ae-badge-dot"></span>{fw}</span>
                <span class="ae-badge"><span class="ae-badge-dot cyan"></span>Input {in_shape}</span>
                <span class="ae-badge"><span class="ae-badge-dot emerald"></span>{params_str}</span>
                <span class="ae-badge">Out: {act}</span>
                <span class="ae-badge">{fname}</span>
            </div>
        </div>
        """
    )


def render_noise_readout_html(noise_result: NoiseResult, mse_noisy: float) -> str:
    """Build compact live readout showing exact applied Noisy Input MSE and parameters."""
    params = html.escape(noise_result.summary_label)
    seed_str = f"Seed #{noise_result.seed}"
    return _compact_html(
        f"""
        <div class="ae-noise-readout">
            <span class="ae-readout-label">Noisy Input MSE</span>
            <span class="ae-readout-value">{mse_noisy:.5f}</span>
            <span class="ae-readout-sub">{params} · {seed_str}</span>
        </div>
        """
    )


def render_comparison_grid_html(
    clean_uri: str,
    noisy_uri: str,
    denoised_uri: str,
    heatmap_uri: str,
    source_badge: str,
    noise_pct: float,
    noise_param_label: str,
    metrics: DenoisingMetrics,
    heatmap_vmax: float,
) -> str:
    """Render the 4-card side-by-side visual comparison grid with overlaid badges."""
    pct = metrics.noise_reduction_pct
    if pct is None:
        featured_cls = "featured-neutral"
        overlay_cls = "neutral"
    elif pct >= 0:
        featured_cls = "featured"
        overlay_cls = "good"
    else:
        featured_cls = "featured-amber"
        overlay_cls = "warn"

    reduction_text = html.escape(format_noise_reduction(pct))
    src_text = html.escape(source_badge)
    noise_pill = f"Noise: {int(round(noise_pct))}%"
    param_text = html.escape(noise_param_label)

    return _compact_html(
        f"""
        <div class="ae-comp-grid">
            <div class="ae-img-card">
                <div class="ae-card-head">
                    <div>
                        <div class="ae-card-step">01 · Reference</div>
                        <div class="ae-card-title">Clean Original</div>
                    </div>
                    <span class="ae-card-dim">28×28</span>
                </div>
                <div class="ae-img-stage">
                    <span class="ae-pill">{src_text}</span>
                    <img src="{clean_uri}" alt="Clean original digit"/>
                </div>
                <div class="ae-card-foot">
                    <span>float32 [0, 1]</span>
                    <span>Target</span>
                </div>
            </div>

            <div class="ae-img-card">
                <div class="ae-card-head">
                    <div>
                        <div class="ae-card-step">02 · Corrupted</div>
                        <div class="ae-card-title">Noisy Input</div>
                    </div>
                    <span class="ae-card-dim">28×28</span>
                </div>
                <div class="ae-img-stage">
                    <span class="ae-pill cyan">{noise_pill}</span>
                    <img src="{noisy_uri}" alt="Noisy input digit"/>
                </div>
                <div class="ae-card-foot">
                    <span>{param_text}</span>
                    <span>MSE {metrics.mse_noisy:.4f}</span>
                </div>
            </div>

            <div class="ae-img-card {featured_cls}">
                <div class="ae-card-head">
                    <div>
                        <div class="ae-card-step">03 · Reconstruction</div>
                        <div class="ae-card-title">Denoised Output</div>
                    </div>
                    <span class="ae-card-dim">28×28</span>
                </div>
                <div class="ae-img-stage">
                    <img src="{denoised_uri}" alt="Denoised output digit"/>
                    <span class="ae-reduction-overlay {overlay_cls}">{reduction_text}</span>
                </div>
                <div class="ae-card-foot">
                    <span>Clipped [0, 1]</span>
                    <span>MSE {metrics.mse_denoised:.4f}</span>
                </div>
            </div>

            <div class="ae-img-card">
                <div class="ae-card-head">
                    <div>
                        <div class="ae-card-step">04 · Residual Map</div>
                        <div class="ae-card-title">|Clean − Denoised|</div>
                    </div>
                    <span class="ae-card-dim">Error</span>
                </div>
                <div class="ae-img-stage">
                    <span class="ae-pill amber">Max {metrics.residual_max:.2f}</span>
                    <img src="{heatmap_uri}" alt="Residual error heatmap"/>
                </div>
                <div class="ae-colorbar-wrap">
                    <div class="ae-colorbar-bar"></div>
                    <div class="ae-colorbar-ticks">
                        <span>0.00</span>
                        <span>{heatmap_vmax * 0.5:.2f}</span>
                        <span>{heatmap_vmax:.2f}</span>
                    </div>
                </div>
            </div>
        </div>
        """
    )


def render_kpi_row_html(metrics: DenoisingMetrics) -> str:
    """Render the quantitative KPI metrics row with hero Noise Reduced (%) card."""
    pct = metrics.noise_reduction_pct
    if pct is None:
        hero_cls = "hero-neutral"
        num_cls = "neutral"
        chip_cls = "neutral"
        chip_text = "No Noise"
        hero_val = "N/A (Add noise)"
        bar_width = 0.0
        bar_cls = ""
        hero_sub = "Move the noise slider above 0% to measure reduction."
    elif pct >= 0:
        hero_cls = "hero"
        num_cls = ""
        chip_cls = ""
        chip_text = "Strong" if pct >= 60.0 else ("Improved" if pct >= 25.0 else "Modest")
        hero_val = f"↓ {pct:.1f}%"
        bar_width = min(max(pct, 0.0), 100.0)
        bar_cls = ""
        hero_sub = "Formula: 1 − (MSE_out / MSE_in)"
    else:
        hero_cls = "hero-warn"
        num_cls = "warn"
        chip_cls = "warn"
        chip_text = "Higher Error"
        hero_val = f"↑ {abs(pct):.1f}%"
        bar_width = min(abs(pct), 100.0)
        bar_cls = "warn"
        hero_sub = "Reconstruction error exceeded input noise MSE."

    psnr_before = format_psnr(metrics.psnr_noisy_db)
    psnr_after = format_psnr(metrics.psnr_denoised_db)
    if metrics.psnr_gain_db is None:
        psnr_chip_cls = "neutral"
        psnr_chip_text = "Exact" if math.isinf(metrics.psnr_noisy_db) else "—"
        psnr_main = psnr_after
    else:
        sign = "+" if metrics.psnr_gain_db >= 0 else ""
        psnr_chip_cls = "cyan" if metrics.psnr_gain_db >= 0 else "warn"
        psnr_chip_text = f"{sign}{metrics.psnr_gain_db:.2f} dB"
        psnr_main = psnr_after

    latency_str = f"{metrics.latency_ms:.2f} ms" if metrics.latency_ms is not None else "—"

    return _compact_html(
        f"""
        <div class="ae-kpi-grid">
            <div class="ae-kpi-card {hero_cls}">
                <div class="ae-kpi-top">
                    <span class="ae-kpi-label">Noise Reduced</span>
                    <span class="ae-status-chip {chip_cls}">{chip_text}</span>
                </div>
                <div class="ae-kpi-value hero-num {num_cls}">{hero_val}</div>
                <div class="ae-progress-track">
                    <div class="ae-progress-fill {bar_cls}" style="width: {bar_width:.1f}%;"></div>
                </div>
                <div class="ae-kpi-sub">{hero_sub}</div>
            </div>

            <div class="ae-kpi-card">
                <div class="ae-kpi-top">
                    <span class="ae-kpi-label">MSE Improvement</span>
                </div>
                <div class="ae-kpi-value">{metrics.mse_denoised:.4f}</div>
                <div class="ae-kpi-sub">{metrics.mse_noisy:.4f} → {metrics.mse_denoised:.4f}</div>
            </div>

            <div class="ae-kpi-card">
                <div class="ae-kpi-top">
                    <span class="ae-kpi-label">PSNR Gain</span>
                    <span class="ae-status-chip {psnr_chip_cls}">{psnr_chip_text}</span>
                </div>
                <div class="ae-kpi-value cyan">{psnr_main}</div>
                <div class="ae-kpi-sub">{psnr_before} → {psnr_after}</div>
            </div>

            <div class="ae-kpi-card">
                <div class="ae-kpi-top">
                    <span class="ae-kpi-label">MAE</span>
                </div>
                <div class="ae-kpi-value">{metrics.mae_denoised:.4f}</div>
                <div class="ae-kpi-sub">{metrics.mae_noisy:.4f} → {metrics.mae_denoised:.4f}</div>
            </div>

            <div class="ae-kpi-card">
                <div class="ae-kpi-top">
                    <span class="ae-kpi-label">Latency</span>
                    <span class="ae-status-chip neutral">CPU</span>
                </div>
                <div class="ae-kpi-value">{latency_str}</div>
                <div class="ae-kpi-sub">Single-image forward pass</div>
            </div>
        </div>
        """
    )


def render_architecture_html(metadata: ModelMetadata) -> str:
    """Render layer table and verified notebook/model preprocessing parity notes."""
    saved_note = (
        f"Saved with Keras <code>{html.escape(metadata.saved_keras_version)}</code>"
        if metadata.saved_keras_version
        else "Loaded natively"
    )
    latent = html.escape(str(metadata.latent_shape)) if metadata.latent_shape else "N/A"
    rows_html = []
    for row in metadata.layers:
        rows_html.append(
            f"<tr>"
            f"<td>{html.escape(row['name'])}</td>"
            f"<td>{html.escape(row['type'])}</td>"
            f"<td>{html.escape(row['output_shape'])}</td>"
            f"<td>{html.escape(row['activation'])}</td>"
            f"<td>{html.escape(row['params'])}</td>"
            f"</tr>"
        )
    table_body = "".join(rows_html)
    compat_note = (
        " Loaded via HDF5 sanitized config + exact weights (cross-version Keras compatibility)."
        if metadata.loaded_via == "compat_h5"
        else ""
    )
    return _compact_html(
        f"""
        <div class="ae-arch-note">
            <strong>Verified Parity with <code>AutoEncoders_Task_Submission.ipynb</code>:</strong>
            Input normalized by <code>/ 255.0</code> to <code>float32 [0, 1]</code>, noisy inputs clipped with
            <code>np.clip(x, 0.0, 1.0)</code> (training noise <code>σ = 0.30</code> corresponds to <code>50%</code> on the slider).
            The saved model file <code>{html.escape(metadata.filename)}</code> ({metadata.file_size_kb:.1f} KB, {saved_note})
            uses a final <code>{html.escape(metadata.final_activation)}</code> activation, so predictions are clipped to <code>[0, 1]</code>
            before rendering and metric computation. Bottleneck latent shape: <code>{latent}</code>.{compat_note}
        </div>
        <table class="ae-arch-table">
            <thead>
                <tr>
                    <th>Layer</th>
                    <th>Type</th>
                    <th>Output Shape</th>
                    <th>Activation</th>
                    <th>Params</th>
                </tr>
            </thead>
            <tbody>{table_body}</tbody>
        </table>
        """
    )

