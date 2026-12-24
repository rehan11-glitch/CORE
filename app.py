import streamlit as st
import fitz
import hashlib
import json
import os
import re
import io
import base64
import html
import difflib
from datetime import datetime, date
import numpy as np
from groq import Groq

try:
    from dateutil import parser as date_parser
except ImportError:
    date_parser = None

try:
    from docx import Document
except ImportError:
    Document = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    import pytesseract
except ImportError:
    pytesseract = None


# =========================================================
# CORE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="CORE | Intelligent Document AI",
    page_icon="🟠",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_ID = "openai/gpt-oss-120b"
VISION_MODEL_ID = "qwen/qwen3.8-27b"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

DEFAULTS = {
    "theme": "Dark",
    "messages": [],
    "documents": {},
    "verify_report": None,
    "verify_decisions": {},
    "verify_authority": None,
    "manual_api_key": "",
    "toast_message": "",
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# SAFE HTML RENDERING HELPER
# =========================================================

def render_html(markup: str):
    if hasattr(st, "html"):
        st.html(markup)
    else:
        compact = re.sub(r"\n\s*", "", markup)
        st.markdown(compact, unsafe_allow_html=True)


def render_sidebar_html(markup: str):
    if hasattr(st.sidebar, "html"):
        st.sidebar.html(markup)
    else:
        compact = re.sub(r"\n\s*", "", markup)
        st.sidebar.markdown(compact, unsafe_allow_html=True)


# =========================================================
# THEME SYSTEM (SILVER / MONOCHROME METALLIC + ORANGE ACCENTS)
# =========================================================

DARK = st.session_state.theme == "Dark"

if DARK:
    C = {
        "bg": "#08090A",
        "bg_glow": "#1A1D21",
        "panel": "#111316",
        "panel2": "#171A1F",
        "text": "#F2F2F0",
        "muted": "#8E9299",
        "line": "#242930",
        "accent": "#FF7A1A",
        "accent2": "#FF9B4A",
        "silver": "#D9DCE0",
        "silver_dim": "#6F757E",
        "input": "#0D0F12",
        "soft": "#211A14",
        "success": "#39C98A",
        "danger": "#FF6868",
        "warning": "#F5A524",
        "info": "#60A5FA",
    }
else:
    C = {
        "bg": "#F4F5F7",
        "bg_glow": "#FFFFFF",
        "panel": "#FFFFFF",
        "panel2": "#ECEEF2",
        "text": "#141619",
        "muted": "#646973",
        "line": "#DCE0E6",
        "accent": "#F26A13",
        "accent2": "#D95708",
        "silver": "#2A2E35",
        "silver_dim": "#8B919B",
        "input": "#FFFFFF",
        "soft": "#FFF0E5",
        "success": "#16885B",
        "danger": "#D94848",
        "warning": "#B7791F",
        "info": "#2563EB",
    }


STYLE_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&family=Syncopate:wght@400;700&display=swap');

:root {{
    --core-bg: {C['bg']};
    --core-glow: {C['bg_glow']};
    --core-panel: {C['panel']};
    --core-panel2: {C['panel2']};
    --core-text: {C['text']};
    --core-muted: {C['muted']};
    --core-line: {C['line']};
    --core-accent: {C['accent']};
    --core-silver: {C['silver']};
    --core-silver-dim: {C['silver_dim']};
    --core-soft: {C['soft']};
    --core-success: {C['success']};
    --core-danger: {C['danger']};
    --core-warning: {C['warning']};
    --core-info: {C['info']};
}}

html, body, [data-testid="stAppViewContainer"] {{
    background: var(--core-bg);
    color: var(--core-text);
    font-family: 'DM Sans', sans-serif;
}}

/* Atmospheric dark texture / orbital halo */
[data-testid="stAppViewContainer"]::before {{
    content: "";
    position: fixed;
    inset: 0;
    background:
        radial-gradient(ellipse 65% 55% at 50% 42%,
            rgba(255,255,255,0.045) 0%,
            rgba(255,255,255,0.015) 35%,
            transparent 70%),
        radial-gradient(circle at 82% 18%,
            rgba(255,122,26,0.08), transparent 45%),
        radial-gradient(circle at 18% 85%,
            rgba(255,255,255,0.03), transparent 50%);
    pointer-events: none;
    z-index: 0;
}}

/* Subtle orbital ring texture */
[data-testid="stAppViewContainer"]::after {{
    content: "";
    position: fixed;
    top: 50%;
    left: 50%;
    width: 920px;
    height: 920px;
    transform: translate(-50%, -50%);
    border-radius: 50%;
    border: 1px solid rgba(255,255,255,0.035);
    box-shadow:
        0 0 120px rgba(255,255,255,0.02) inset,
        0 0 80px rgba(255,255,255,0.015);
    pointer-events: none;
    z-index: 0;
    animation: slowOrbit 26s linear infinite;
}}

@keyframes slowOrbit {{
    from {{ transform: translate(-50%, -50%) rotate(0deg); }}
    to   {{ transform: translate(-50%, -50%) rotate(360deg); }}
}}

[data-testid="stHeader"] {{
    background: transparent;
}}

[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, var(--core-panel), var(--core-bg));
    border-right: 1px solid var(--core-line);
}}

.block-container {{
    padding-top: 1.4rem;
    padding-bottom: 3rem;
    max-width: 1450px;
    position: relative;
    z-index: 1;
}}

h1, h2, h3 {{
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--core-text) !important;
}}

p, label, li {{
    color: var(--core-text);
}}

/* ================= BRAND LOCKUP (matches reference image) ================= */

.core-brand {{
    display: flex;
    align-items: center;
    gap: 16px;
    margin: 4px 0 8px 0;
}}

.core-mark {{
    width: 58px;
    height: 58px;
    border-radius: 16px;
    background: linear-gradient(145deg, #262B32 0%, #0E1013 60%, #1C2026 100%);
    border: 1px solid rgba(255,255,255,0.12);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow:
        0 10px 30px rgba(0,0,0,.55),
        inset 0 1px 0 rgba(255,255,255,.18);
    flex-shrink: 0;
    position: relative;
    overflow: hidden;
    transition: transform .4s cubic-bezier(.22,1,.36,1),
                box-shadow .4s ease,
                border-color .4s ease;
}}

.core-mark::before {{
    content: "";
    position: absolute;
    inset: -40%;
    background: conic-gradient(
        from 0deg,
        transparent 0deg,
        rgba(255,255,255,.16) 70deg,
        transparent 140deg,
        rgba(255,255,255,.08) 240deg,
        transparent 320deg
    );
    animation: logoSheen 7s linear infinite;
    pointer-events: none;
}}

@keyframes logoSheen {{
    from {{ transform: rotate(0deg); }}
    to   {{ transform: rotate(360deg); }}
}}

.core-mark:hover {{
    transform: translateY(-2px) scale(1.04);
    border-color: rgba(255,255,255,.28);
    box-shadow:
        0 16px 38px rgba(0,0,0,.65),
        0 0 24px rgba(255,122,26,.18),
        inset 0 1px 0 rgba(255,255,255,.25);
}}

.core-wordmark-wrap {{
    display: flex;
    align-items: center;
    gap: 12px;
}}

.core-divider {{
    width: 1px;
    height: 32px;
    background: linear-gradient(
        to bottom,
        transparent,
        rgba(255,255,255,.35),
        transparent
    );
}}

.core-wordmark {{
    font-family: 'Syncopate', 'Space Grotesk', sans-serif;
    font-size: 28px;
    line-height: 1;
    font-weight: 700;
    letter-spacing: 5px;
    color: var(--core-silver);
    text-shadow: 0 2px 14px rgba(255,255,255,.14);
}}

.core-wordmark .seg-e {{
    display: inline-block;
    margin-left: 2px;
    letter-spacing: 0;
    color: var(--core-silver);
}}

.core-subtitle {{
    color: var(--core-muted);
    font-size: 12px;
    margin-top: 6px;
    letter-spacing: 1.4px;
    text-transform: uppercase;
}}

.eyebrow {{
    font-size: 11px;
    letter-spacing: 2.2px;
    text-transform: uppercase;
    font-weight: 800;
    color: var(--core-muted);
}}

/* ================= HERO ================= */

.hero {{
    background:
        radial-gradient(ellipse 70% 120% at 50% 0%, rgba(255,255,255,.06), transparent 65%),
        linear-gradient(145deg, var(--core-panel), var(--core-bg));
    border: 1px solid var(--core-line);
    border-radius: 24px;
    padding: 28px 30px;
    margin: 16px 0 22px 0;
    position: relative;
    overflow: hidden;
    animation: fadeSlideUp .6s cubic-bezier(.22,1,.36,1) both;
    box-shadow: 0 14px 40px rgba(0,0,0,.32);
}}

.hero::before {{
    content: "";
    position: absolute;
    top: -120px;
    left: 50%;
    width: 520px;
    height: 260px;
    transform: translateX(-50%);
    background: radial-gradient(ellipse, rgba(255,255,255,.08), transparent 70%);
    pointer-events: none;
}}

.hero h1 {{
    font-size: 31px;
    margin: 8px 0 6px 0;
    letter-spacing: -0.6px;
}}

.hero p {{
    color: var(--core-muted);
    margin: 0;
    font-size: 14px;
}}

/* ================= CARDS / METRICS ================= */

.metric {{
    background: linear-gradient(160deg, var(--core-panel), var(--core-panel2));
    border: 1px solid var(--core-line);
    border-radius: 17px;
    padding: 16px 18px;
    min-height: 88px;
    transition: transform .25s cubic-bezier(.22,1,.36,1),
                border-color .25s ease,
                box-shadow .25s ease;
}}

.metric:hover {{
    transform: translateY(-2px);
    border-color: var(--core-accent);
    box-shadow: 0 10px 26px rgba(255,122,26,.14);
}}

.metric-label {{
    font-size: 11px;
    color: var(--core-muted);
    text-transform: uppercase;
    letter-spacing: 1.2px;
    font-weight: 700;
}}

.metric-value {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 24px;
    font-weight: 700;
    margin-top: 5px;
    color: var(--core-text);
}}

.panel {{
    background: var(--core-panel);
    border: 1px solid var(--core-line);
    border-radius: 18px;
    padding: 18px 20px;
    margin: 10px 0;
    animation: fadeSlideUp .5s cubic-bezier(.22,1,.36,1) both;
}}

.muted {{
    color: var(--core-muted) !important;
}}

.status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 12px;
    border-radius: 99px;
    background: var(--core-soft);
    color: var(--core-accent);
    font-size: 11px;
    font-weight: 800;
    letter-spacing: .5px;
}}

.status-pill .pulse-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--core-accent);
    box-shadow: 0 0 0 0 rgba(255,122,26,.5);
    animation: pulseRing 1.8s infinite;
}}

@keyframes pulseRing {{
    0% {{ box-shadow: 0 0 0 0 rgba(255,122,26,.55); }}
    70% {{ box-shadow: 0 0 0 9px rgba(255,122,26,0); }}
    100% {{ box-shadow: 0 0 0 0 rgba(255,122,26,0); }}
}}

/* ================= BUTTONS ================= */

div.stButton > button,
div.stDownloadButton > button {{
    position: relative;
    overflow: hidden;
    border-radius: 11px;
    border: 1px solid var(--core-line);
    font-weight: 700;
    min-height: 42px;
    transition: transform .18s cubic-bezier(.22,1,.36,1),
                box-shadow .22s ease,
                border-color .2s ease,
                background .25s ease;
}}

div.stButton > button:hover,
div.stDownloadButton > button:hover {{
    transform: translateY(-2px);
    border-color: var(--core-accent);
    color: var(--core-accent);
}}

div.stButton > button:active,
div.stDownloadButton > button:active {{
    transform: translateY(0) scale(.985);
    transition: transform .06s ease;
}}

div.stButton > button[kind="primary"] {{
    background: linear-gradient(135deg, var(--core-accent), {C['accent2']});
    color: #fff;
    border: 0;
    box-shadow: 0 4px 18px rgba(242,106,19,.28);
}}

div.stButton > button[kind="primary"]:hover {{
    color: #fff;
    box-shadow: 0 10px 28px rgba(242,106,19,.42);
}}

div.stButton > button[kind="primary"]::before {{
    content: "";
    position: absolute;
    top: 0;
    left: -120%;
    width: 80%;
    height: 100%;
    background: linear-gradient(
        100deg,
        transparent 0%,
        rgba(255,255,255,.38) 50%,
        transparent 100%
    );
    transform: skewX(-20deg);
    animation: shimmerSweep 3.6s ease-in-out infinite;
    pointer-events: none;
}}

@keyframes shimmerSweep {{
    0% {{ left: -120%; }}
    55% {{ left: 130%; }}
    100% {{ left: 130%; }}
}}

div.stButton > button::after,
div.stDownloadButton > button::after {{
    content: "";
    position: absolute;
    inset: 0;
    border-radius: inherit;
    background: radial-gradient(circle at center,
        rgba(255,255,255,.35) 0%, transparent 55%);
    opacity: 0;
    transform: scale(.4);
    transition: opacity .35s ease, transform .45s ease;
    pointer-events: none;
}}

div.stButton > button:active::after,
div.stDownloadButton > button:active::after {{
    opacity: 1;
    transform: scale(1.25);
    transition: opacity .05s ease, transform .35s ease;
}}

/* ================= INPUTS / UPLOADER ================= */

[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {{
    background: var(--core-input);
    color: var(--core-text);
    border: 1px solid var(--core-line);
    border-radius: 10px;
    transition: border-color .2s ease, box-shadow .2s ease;
}}

[data-testid="stTextInput"] input:focus,
[data-testid="stTextArea"] textarea:focus {{
    border-color: var(--core-accent);
    box-shadow: 0 0 0 3px rgba(255,122,26,.16);
}}

[data-testid="stFileUploader"] section {{
    background: var(--core-panel2);
    border: 1px dashed var(--core-line);
    border-radius: 14px;
    transition: border-color .25s ease, background .25s ease;
}}

[data-testid="stFileUploader"] section:hover {{
    border-color: var(--core-accent);
}}

[data-testid="stAlert"] {{
    border-radius: 12px;
    animation: fadeSlideUp .35s cubic-bezier(.22,1,.36,1) both;
}}

.stChatMessage {{
    border: 1px solid var(--core-line);
    border-radius: 14px;
    animation: fadeSlideUp .35s cubic-bezier(.22,1,.36,1) both;
}}

[data-testid="stExpander"] {{
    border: 1px solid var(--core-line);
    border-radius: 12px;
    margin-bottom: 8px;
    transition: border-color .25s ease, box-shadow .25s ease,
                transform .2s cubic-bezier(.22,1,.36,1);
    animation: fadeSlideUp .35s cubic-bezier(.22,1,.36,1) both;
}}

[data-testid="stExpander"]:hover {{
    border-color: var(--core-accent);
    box-shadow: 0 6px 20px rgba(255,122,26,.12);
    transform: translateY(-1px);
}}

@keyframes fadeSlideUp {{
    from {{ opacity: 0; transform: translateY(10px); }}
    to   {{ opacity: 1; transform: translateY(0); }}
}}

.stProgress > div > div > div > div {{
    transition: width .45s cubic-bezier(.22,1,.36,1);
    background: linear-gradient(90deg, var(--core-accent), {C['accent2']});
}}

/* ================= TOAST ================= */

.core-toast {{
    position: fixed;
    bottom: 26px;
    right: 26px;
    z-index: 9999;
    padding: 12px 18px;
    border-radius: 12px;
    background: var(--core-panel);
    border: 1px solid var(--core-accent);
    color: var(--core-text);
    font-size: 13px;
    font-weight: 600;
    box-shadow: 0 12px 32px rgba(0,0,0,.45);
    animation: toastIn .4s cubic-bezier(.22,1,.36,1) both,
               toastOut .4s ease 3.2s both;
}}

@keyframes toastIn {{
    from {{ opacity: 0; transform: translateY(14px) scale(.96); }}
    to   {{ opacity: 1; transform: translateY(0) scale(1); }}
}}

@keyframes toastOut {{
    from {{ opacity: 1; transform: translateY(0) scale(1); }}
    to   {{ opacity: 0; transform: translateY(10px) scale(.98); }}
}}

/* ================= DIFF INSPECTOR ================= */

.diff-box {{
    background: var(--core-panel2);
    border: 1px solid var(--core-line);
    border-radius: 14px;
    padding: 16px;
    margin: 10px 0;
}}

.diff-chip {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 8px 14px;
    border-radius: 10px;
    background: var(--core-panel);
    border: 1px solid var(--core-line);
    font-size: 13px;
    font-weight: 600;
}}

.diff-chip .doc-name {{
    color: var(--core-muted);
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}}

.diff-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-top: 10px;
}}

.diff-col {{
    background: var(--core-panel);
    border: 1px solid var(--core-line);
    border-radius: 12px;
    padding: 12px;
}}

.diff-col .label {{
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: var(--core-muted);
    font-weight: 700;
    margin-bottom: 6px;
}}

.diff-col .value {{
    font-size: 15px;
    font-weight: 700;
    word-break: break-word;
    line-height: 1.5;
}}

.char-add {{
    background: rgba(57,201,138,.24);
    color: var(--core-success);
    padding: 0 3px;
    border-radius: 4px;
    font-weight: 800;
}}

.char-del {{
    background: rgba(255,104,104,.24);
    color: var(--core-danger);
    padding: 0 3px;
    border-radius: 4px;
    font-weight: 800;
    text-decoration: line-through;
}}

.char-same {{
    color: var(--core-text);
}}

.badge {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 99px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: .4px;
    text-transform: uppercase;
}}

.badge.exact {{
    background: rgba(57,201,138,.12);
    color: var(--core-success);
    border: 1px solid rgba(57,201,138,.3);
}}

.badge.minor {{
    background: rgba(245,165,36,.12);
    color: var(--core-warning);
    border: 1px solid rgba(245,165,36,.3);
}}

.badge.mismatch {{
    background: rgba(255,104,104,.12);
    color: var(--core-danger);
    border: 1px solid rgba(255,104,104,.3);
}}

.badge.partial {{
    background: rgba(96,165,250,.12);
    color: var(--core-info);
    border: 1px solid rgba(96,165,250,.3);
}}

.badge.na {{
    background: rgba(164,167,174,.12);
    color: var(--core-muted);
    border: 1px solid rgba(164,167,174,.3);
}}

hr {{
    border-color: var(--core-line);
}}

footer {{
    visibility: hidden;
}}

@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        animation-duration: .001ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: .001ms !important;
    }}
}}
</style>
"""

render_html(STYLE_CSS)


# =========================================================
# CORE LOGO SVG — matches reference: thick metallic C + divider + CORE
# =========================================================

def logo_svg(width=36):
    """Crescent 'C' mark with metallic gradient, matching the reference image."""
    return (
        f'<svg width="{width}" height="{width}" viewBox="0 0 64 64" fill="none" '
        'xmlns="http://www.w3.org/2000/svg">'
        '<defs>'
        '<linearGradient id="cGrad" x1="8" y1="8" x2="56" y2="56" '
        'gradientUnits="userSpaceOnUse">'
        '<stop offset="0%" stop-color="#FFFFFF"/>'
        '<stop offset="45%" stop-color="#C9CDD3"/>'
        '<stop offset="100%" stop-color="#7B818A"/>'
        '</linearGradient>'
        '</defs>'
        '<path d="M46 14.5 C41.2 10.6 35.1 8.5 28.6 8.5 '
        'C15.4 8.5 5.5 18.9 5.5 32 '
        'C5.5 45.1 15.4 55.5 28.6 55.5 '
        'C35.1 55.5 41.2 53.4 46 49.5" '
        'stroke="url(#cGrad)" stroke-width="10.5" stroke-linecap="butt" fill="none"/>'
        '</svg>'
    )


def core_brand_html(subtitle="INTELLIGENT DOCUMENT AI", subtitle_extra=""):
    """Renders the full CORE lockup: metallic C | segmented CORE wordmark."""
    wordmark = (
        '<div class="core-wordmark-wrap">'
        '<div class="core-wordmark">'
        'C<span>O</span><span>R</span>'
        '<span class="seg-e">Ξ</span>'
        '</div>'
        '</div>'
    )
    sub = f'<div class="core-subtitle">{html.escape(subtitle)}</div>'
    if subtitle_extra:
        sub += f'<div class="core-subtitle" style="text-transform:none;letter-spacing:0;">{html.escape(subtitle_extra)}</div>'

    return (
        '<div class="core-brand">'
        f'<div class="core-mark">{logo_svg(36)}</div>'
        '<div class="core-divider"></div>'
        '<div>'
        f'{wordmark}'
        f'{sub}'
        '</div>'
        '</div>'
    )


# =========================================================
# GROQ AI CONNECTION
# =========================================================

def get_api_key():
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        secret_key = ""

    return (
        secret_key
        or os.getenv("GROQ_API_KEY", "")
        or st.session_state.get("manual_api_key", "")
    )


def get_groq_client():
    key = get_api_key()
    if not key:
        raise ValueError(
            "Groq API key is missing. Add GROQ_API_KEY "
            "in Streamlit Secrets or enter it in the sidebar."
        )

    return Groq(api_key=key, timeout=90.0, max_retries=2)


def ask_groq(
    prompt,
    system_prompt="You are CORE, a precise and helpful document AI assistant."
):
    client = get_groq_client()
    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_completion_tokens=3000,
    )

    answer = response.choices[0].message.content
    if not answer:
        raise RuntimeError("The AI returned an empty response. Please try again.")

    return answer.strip()


def ask_groq_vision(image_bytes: bytes, mime_type: str, prompt: str):
    client = get_groq_client()
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    data_url = f"data:{mime_type};base64,{b64}"

    response = client.chat.completions.create(
        model=VISION_MODEL_ID,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        temperature=0.0,
        max_completion_tokens=3000,
    )

    answer = response.choices[0].message.content
    if not answer:
        raise RuntimeError("Vision model returned an empty response.")

    return answer.strip()


def friendly_error(error):
    message = str(error)
    lower = message.lower()

    if "401" in lower or "invalid_api_key" in lower:
        return "Groq rejected the API key. Check your GROQ_API_KEY secret."
    if "403" in lower or "permission" in lower:
        return "This API key does not have permission to use the selected Groq model."
    if "404" in lower or "model_not_found" in lower:
        return (
            f"Groq could not find model {MODEL_ID} or {VISION_MODEL_ID} "
            "for this API key. Check the active model list in your Groq account."
        )
    if "429" in lower or "rate_limit" in lower:
        return "Groq rate limit reached. Wait a little and try again."
    if "timeout" in lower:
        return "The AI request timed out. Please try again."

    return f"CORE could not complete the request: {message}"


# =========================================================
# OCR + DOCUMENT EXTRACTION
# =========================================================

OCR_PROMPT = (
    "Extract all readable text from this document image exactly as it appears. "
    "Preserve line breaks, numbers, names, dates, and addresses. "
    "Do not summarize, explain, or add commentary. Return plain text only."
)


def ocr_image_bytes(image_bytes: bytes, mime_type: str) -> str:
    if pytesseract is not None and Image is not None:
        try:
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            text = pytesseract.image_to_string(img)
            if text and text.strip():
                return text.strip()
        except Exception:
            pass

    try:
        vision_bytes = image_bytes
        vision_mime = mime_type

        if len(vision_bytes) > 15 * 1024 * 1024 and Image is not None:
            src = Image.open(io.BytesIO(vision_bytes)).convert("RGB")
            src.thumbnail((2400, 2400))
            buf = io.BytesIO()
            src.save(buf, format="JPEG", quality=85, optimize=True)
            vision_bytes = buf.getvalue()
            vision_mime = "image/jpeg"

        text = ask_groq_vision(vision_bytes, vision_mime, OCR_PROMPT)
        if text and text.strip():
            return text.strip()
    except Exception as exc:
        raise ValueError(
            f"OCR failed. Ensure Tesseract is installed or Groq Vision is accessible. ({exc})"
        )

    raise ValueError("OCR failed: no text extracted.")


def extract_pdf(uploaded_file):
    data = uploaded_file.getvalue()
    pdf = fitz.open(stream=data, filetype="pdf")
    page_count = len(pdf)

    pages_text = []
    scanned_pages = 0

    for page in pdf:
        page_text = page.get_text("text").strip()

        if page_text:
            pages_text.append(page_text)
            continue

        scanned_pages += 1
        pix = page.get_pixmap(dpi=150)
        img_bytes = pix.tobytes("jpeg", jpg_quality=80)
        pix = None

        ocr_text = ocr_image_bytes(img_bytes, "image/jpeg")
        pages_text.append(ocr_text)

    pdf.close()

    text = "\n".join(pages_text).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)

    if not text:
        raise ValueError(f"No readable text found in {uploaded_file.name}.")

    return {
        "name": uploaded_file.name,
        "text": text,
        "hash": hashlib.sha256(data).hexdigest(),
        "pages": page_count,
        "characters": len(text),
        "ocr_pages": scanned_pages,
    }


def extract_docx(uploaded_file):
    if Document is None:
        raise RuntimeError("python-docx is not installed.")

    data = uploaded_file.getvalue()
    doc = Document(io.BytesIO(data))
    text = "\n".join(p.text for p in doc.paragraphs).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)

    if not text:
        raise ValueError(f"No readable text found in {uploaded_file.name}.")

    return {
        "name": uploaded_file.name,
        "text": text,
        "hash": hashlib.sha256(data).hexdigest(),
        "pages": None,
        "characters": len(text),
        "ocr_pages": 0,
    }


def extract_txt(uploaded_file):
    data = uploaded_file.getvalue()
    text = data.decode("utf-8", errors="ignore").strip()
    text = re.sub(r"\n{3,}", "\n\n", text)

    if not text:
        raise ValueError(f"No readable text found in {uploaded_file.name}.")

    return {
        "name": uploaded_file.name,
        "text": text,
        "hash": hashlib.sha256(data).hexdigest(),
        "pages": None,
        "characters": len(text),
        "ocr_pages": 0,
    }


def extract_image(uploaded_file):
    data = uploaded_file.getvalue()
    suffix = uploaded_file.name.lower().rsplit(".", 1)[-1]

    mime = {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
    }.get(suffix, "image/png")

    text = ocr_image_bytes(data, mime)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    if not text:
        raise ValueError(f"OCR returned no text for {uploaded_file.name}.")

    return {
        "name": uploaded_file.name,
        "text": text,
        "hash": hashlib.sha256(data).hexdigest(),
        "pages": 1,
        "characters": len(text),
        "ocr_pages": 1,
    }


def extract_document(uploaded_file):
    name = uploaded_file.name
    suffix = name.lower().rsplit(".", 1)[-1]

    if suffix == "pdf":
        return extract_pdf(uploaded_file)
    if suffix == "docx":
        return extract_docx(uploaded_file)
    if suffix == "txt":
        return extract_txt(uploaded_file)
    if suffix in ("jpg", "jpeg", "png"):
        return extract_image(uploaded_file)

    raise ValueError("Unsupported file type. Upload PDF, DOCX, TXT, JPG or PNG.")


def chunk_text(text, chunk_size=1100, overlap=160):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        part = words[start:start + chunk_size]
        if part:
            chunks.append(" ".join(part))
        start += chunk_size - overlap
    return chunks


# =========================================================
# SEMANTIC SEARCH
# =========================================================

@st.cache_resource(show_spinner=False)
def load_embedding_model():
    if SentenceTransformer is None:
        return None
    return SentenceTransformer(EMBEDDING_MODEL)


def lexical_retrieve(query, chunks, top_k=4):
    query_terms = set(re.findall(r"\w+", query.lower()))
    scored = []

    for chunk in chunks:
        terms = re.findall(r"\w+", chunk.lower())
        score = sum(1 for term in terms if term in query_terms)
        scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)

    results = [chunk for score, chunk in scored[:top_k] if score > 0]
    return results or chunks[:top_k]


def retrieve_context(query, document_texts, top_k=4):
    chunks = []
    for doc_name, text in document_texts.items():
        for part in chunk_text(text):
            chunks.append(f"[Source: {doc_name}]\n{part}")

    if not chunks:
        return ""

    try:
        embedding_model = load_embedding_model()
        if embedding_model is None:
            return "\n\n---\n\n".join(lexical_retrieve(query, chunks, top_k))

        vectors = embedding_model.encode(
            chunks, convert_to_numpy=True, show_progress_bar=False
        )
        query_vector = embedding_model.encode(
            [query], convert_to_numpy=True, show_progress_bar=False
        )[0]

        norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query_vector)
        scores = np.divide(
            vectors @ query_vector,
            norms,
            out=np.zeros(len(chunks), dtype=float),
            where=norms != 0,
        )

        indices = np.argsort(scores)[::-1][:top_k]
        return "\n\n---\n\n".join(chunks[int(i)] for i in indices)

    except Exception:
        return "\n\n---\n\n".join(lexical_retrieve(query, chunks, top_k))


# =========================================================
# CORE VERIFY v5 — DOB CANONICALIZATION + STRICT CRITICAL FIELDS
# =========================================================

VERIFY_FIELDS = [
    "full_name",
    "date_of_birth",
    "document_number",
    "address",
    "phone",
    "email",
    "gender",
    "issue_date",
    "expiry_date",
    "father_name",
    "mother_name",
    "course",
    "roll_number",
]

CRITICAL_FIELDS = {
    "Date Of Birth",
    "Document Number",
    "Roll Number",
    "Email",
}

DATE_FIELDS = {"Date Of Birth", "Issue Date", "Expiry Date"}


def parse_json_response(text):
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise ValueError(
                "The AI did not return valid JSON. Please run verification again."
            )
        return json.loads(match.group(0))


def extract_single_document_fields(doc):
    schema = {field: "" for field in VERIFY_FIELDS}

    prompt = f"""
Read the document text and extract the requested fields.

Return ONLY one valid JSON object.
Use an empty string when a field is absent.
Do not guess or invent missing values.
For dates, preserve the format shown in the document.

Required JSON keys:

{json.dumps(schema)}

Document name:
{doc['name']}

Document text:

{doc['text'][:18000]}
"""

    response = ask_groq(
        prompt,
        "You are a careful document data extraction system. Return valid JSON only.",
    )

    data = parse_json_response(response)

    return {
        field: str(data.get(field, "") or "").strip()
        for field in VERIFY_FIELDS
    }


def extract_multiple_records(doc):
    schema = {field: "" for field in VERIFY_FIELDS}

    prompt = f"""
The document below may contain multiple student/person records.

Extract EVERY distinct record into a JSON array.

Each record must be one valid JSON object with these keys:
{json.dumps(schema)}

Rules:
- Return ONLY a JSON array.
- If there is only one record, return an array with one object.
- Use empty string "" for missing fields.
- Do not invent data.
- Preserve names and dates exactly as written.

Document name:
{doc['name']}

Document text:

{doc['text'][:18000]}
"""

    response = ask_groq(
        prompt,
        "You are a careful document data extraction system. Return a valid JSON array only.",
    )

    data = parse_json_response(response)

    if isinstance(data, dict):
        data = [data]

    if not isinstance(data, list):
        raise ValueError("Could not extract multiple records from the file.")

    records = []
    for idx, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            continue

        cleaned = {
            field: str(item.get(field, "") or "").strip()
            for field in VERIFY_FIELDS
        }

        label = cleaned.get("full_name") or cleaned.get("roll_number") or f"Record {idx}"
        records.append({
            "name": f"{doc['name']} — {label}",
            "fields": cleaned,
        })

    if len(records) < 2:
        raise ValueError(
            "Only one record was found in the single document. "
            "Upload another document or a file with multiple student records."
        )

    return records


# ---------- Canonicalization & exact DOB comparison ----------

def canonical_date(value: str):
    """Parse a date string into YYYY-MM-DD if possible, else return cleaned string."""
    raw = str(value or "").strip()
    if not raw:
        return ""

    # Already ISO
    m = re.match(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$", raw)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            return date(y, mo, d).isoformat()
        except ValueError:
            return raw.lower()

    # DD/MM/YYYY or DD-MM-YYYY (most common in India)
    m = re.match(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})$", raw)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        # Try day-first first (Indian/UK standard)
        try:
            return date(y, b, a).isoformat()
        except ValueError:
            try:
                return date(y, a, b).isoformat()
            except ValueError:
                return raw.lower()

    if date_parser is not None:
        try:
            dt = date_parser.parse(raw, dayfirst=True, fuzzy=True)
            return dt.date().isoformat()
        except Exception:
            pass

    # Fallback: numeric extraction
    nums = re.findall(r"\d+", raw)
    if len(nums) == 3:
        try:
            if len(nums[2]) == 4:
                return date(int(nums[2]), int(nums[1]), int(nums[0])).isoformat()
            if len(nums[0]) == 4:
                return date(int(nums[0]), int(nums[1]), int(nums[2])).isoformat()
        except Exception:
            pass

    return raw.lower()


def normalize_value(value):
    value = str(value or "").strip().lower()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[^\w@.+\-/ ]", "", value)
    return value


def normalize_email(value):
    return str(value or "").strip().lower()


def normalize_doc_number(value):
    v = str(value or "").strip().upper()
    v = re.sub(r"\s+", "", v)
    v = re.sub(r"[^A-Z0-9\-/]", "", v)
    return v


def tokenize_name(value):
    return [t for t in re.split(r"[\s.\-_]+", normalize_value(value)) if t]


# ---------- Pairwise analyzer ----------

def analyze_pair(field: str, val_a: str, val_b: str):
    """
    Compare two values for a field.
    Returns (status, explanation, ratio)
    status: 'exact' | 'minor' | 'mismatch' | 'partial'
    """
    if not str(val_a or "").strip() or not str(val_b or "").strip():
        return ("partial", "One side is missing this field.", 0.0)

    # 1. Date fields -> exact canonical date comparison
    if field in DATE_FIELDS:
        ca = canonical_date(val_a)
        cb = canonical_date(val_b)

        if ca == cb:
            return (
                "exact",
                f"Calendar date matches exactly ({ca}).",
                1.0,
            )

        # Detect day/month swap
        def parts(x):
            p = x.split("-")
            return p if len(p) == 3 else None

        pa, pb = parts(ca), parts(cb)
        if pa and pb:
            if pa[0] == pb[0] and pa[1] == pb[2] and pa[2] == pb[1]:
                return (
                    "mismatch",
                    f"Day and month appear swapped: {val_a} ({ca}) vs {val_b} ({cb}).",
                    0.6,
                )

        return (
            "mismatch",
            f"Calendar dates differ: {ca or val_a} vs {cb or val_b}.",
            0.0,
        )

    # 2. Strict critical identifiers
    if field == "Email":
        ea = normalize_email(val_a)
        eb = normalize_email(val_b)
        if ea == eb:
            return ("exact", "Email addresses match exactly.", 1.0)
        ratio = difflib.SequenceMatcher(None, ea, eb, autojunk=False).ratio()
        return (
            "mismatch",
            f"Email addresses differ ({ea} vs {eb}).",
            ratio,
        )

    if field == "Document Number":
        da = normalize_doc_number(val_a)
        db = normalize_doc_number(val_b)
        if da == db:
            return ("exact", "Document numbers match after removing spaces/formatting.", 1.0)
        ratio = difflib.SequenceMatcher(None, da, db, autojunk=False).ratio()
        return (
            "mismatch",
            f"Document numbers differ: {da} vs {db}.",
            ratio,
        )

    if field == "Roll Number":
        ra = normalize_doc_number(val_a)
        rb = normalize_doc_number(val_b)
        if ra == rb:
            return ("exact", "Roll numbers match.", 1.0)
        ratio = difflib.SequenceMatcher(None, ra, rb, autojunk=False).ratio()
        return (
            "mismatch",
            f"Roll numbers differ: {ra} vs {rb}.",
            ratio,
        )

    # 3. General text comparison (names, addresses, etc.)
    na = normalize_value(val_a)
    nb = normalize_value(val_b)

    if na == nb:
        return ("exact", "Values match after normalization.", 1.0)

    ratio = difflib.SequenceMatcher(None, na, nb, autojunk=False).ratio()

    ta, tb = tokenize_name(val_a), tokenize_name(val_b)
    set_a, set_b = set(ta), set(tb)

    shared = set_a & set_b
    only_a = set_a - set_b
    only_b = set_b - set_a

    reasons = []

    if shared and len(shared) == min(len(set_a), len(set_b)):
        added = ", ".join(sorted(only_b))
        removed = ", ".join(sorted(only_a))
        if added and not removed:
            reasons.append(f"Extra token/suffix added: '{added}'")
        elif removed and not added:
            reasons.append(f"Token/suffix missing: '{removed}'")
        else:
            reasons.append(f"Token difference: removed [{removed}], added [{added}]")
        status = "minor"
    elif len(shared) >= 1 and ratio >= 0.78:
        reasons.append(
            f"High character similarity ({int(ratio*100)}%) — likely spelling/format variation."
        )
        status = "minor"
    else:
        reasons.append(
            f"Values differ significantly (similarity {int(ratio*100)}%)."
        )
        status = "mismatch"

    explanation = " ".join(reasons) if reasons else "Values differ."
    return (status, explanation, ratio)


# ---------- Character diff with correct alignment ----------

def inline_char_diff(a: str, b: str) -> str:
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    parts = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            parts.append(
                f'<span class="char-same">{html.escape(a[i1:i2])}</span>'
            )
        elif tag == "replace":
            parts.append(
                f'<span class="char-del">{html.escape(a[i1:i2])}</span>'
            )
            parts.append(
                f'<span class="char-add">{html.escape(b[j1:j2])}</span>'
            )
        elif tag == "delete":
            parts.append(
                f'<span class="char-del">{html.escape(a[i1:i2])}</span>'
            )
        elif tag == "insert":
            parts.append(
                f'<span class="char-add">{html.escape(b[j1:j2])}</span>'
            )

    return "".join(parts)


def side_by_side_diff_html(label_a: str, val_a: str, label_b: str, val_b: str) -> str:
    """Aligned side-by-side diff view with character highlights."""
    diff_a = inline_char_diff(val_a, val_b)
    diff_b = inline_char_diff(val_b, val_a)

    return (
        '<div class="diff-grid">'
        '<div class="diff-col">'
        f'<div class="label">📄 {html.escape(label_a)}</div>'
        f'<div class="value">{diff_a}</div>'
        '</div>'
        '<div class="diff-col">'
        f'<div class="label">📄 {html.escape(label_b)}</div>'
        f'<div class="value">{diff_b}</div>'
        '</div>'
        '</div>'
    )


# ---------- Full record comparison ----------

def compare_records(extracted_map, authority_doc=None):
    if len(extracted_map) < 2:
        raise ValueError("At least two records/documents are required to compare.")

    rows = []

    for field in VERIFY_FIELDS:
        display_field = field.replace("_", " ").title()

        values = [
            (doc_name, details.get(field, "").strip())
            for doc_name, details in extracted_map.items()
        ]

        present = [(name, value) for name, value in values if value]

        if not present:
            rows.append({
                "Field": display_field,
                "Key": field,
                "Critical": display_field in CRITICAL_FIELDS,
                "Status": "no_applicable",
                "Values": values,
                "Explanation": "No document contains this field.",
                "AuthorityValue": None,
                "AuthorityStatus": None,
            })
            continue

        if len(present) < len(values):
            # Some documents missing this field
            canon = set()
            for _, v in present:
                if display_field in DATE_FIELDS:
                    canon.add(canonical_date(v))
                elif field == "email":
                    canon.add(normalize_email(v))
                elif field in ("document_number", "roll_number"):
                    canon.add(normalize_doc_number(v))
                else:
                    canon.add(normalize_value(v))

            if len(canon) == 1:
                status = "partial"
                explanation = (
                    f"Present in {len(present)} of {len(values)} records/documents with the same value. "
                    "Some records do not contain this field."
                )
            else:
                status = "mismatch"
                explanation = (
                    f"Present in {len(present)} of {len(values)} records/documents, "
                    "and the present values differ."
                )
        else:
            # All documents have a value
            base_doc, base_val = present[0]
            worst = "exact"
            explanations = []

            for other_doc, other_val in present[1:]:
                s, exp, _ = analyze_pair(display_field, base_val, other_val)
                explanations.append(f"{base_doc} vs {other_doc}: {exp}")
                if s == "mismatch":
                    worst = "mismatch"
                elif s == "minor" and worst == "exact":
                    worst = "minor"

            status = worst
            explanation = " | ".join(explanations)

        # Authority comparison
        authority_value = None
        authority_status = None

        if authority_doc and authority_doc in extracted_map:
            authority_value = extracted_map[authority_doc].get(field, "").strip()

            if authority_value:
                others = [
                    (name, val) for name, val in present if name != authority_doc
                ]
                worst = "exact"
                for _, val in others:
                    s, _, _ = analyze_pair(display_field, authority_value, val)
                    if s == "mismatch":
                        worst = "mismatch"
                        break
                    if s == "minor":
                        worst = "minor"
                authority_status = worst
            else:
                authority_status = "missing_in_authority"

        rows.append({
            "Field": display_field,
            "Key": field,
            "Critical": display_field in CRITICAL_FIELDS,
            "Status": status,
            "Values": values,
            "Explanation": explanation,
            "AuthorityValue": authority_value,
            "AuthorityStatus": authority_status,
        })

    return rows


# =========================================================
# CALLBACKS FOR INSPECTOR DECISIONS (fixes state overwrite)
# =========================================================

def set_decision(field, decision):
    current = st.session_state.verify_decisions.get(field, {})
    st.session_state.verify_decisions[field] = {
        "decision": decision,
        "note": current.get("note", ""),
    }
    label = {
        "accepted": f"Marked '{field}' as accepted.",
        "flagged": f"Flagged '{field}' for review.",
        "rejected": f"Rejected '{field}' as discrepancy.",
    }.get(decision, f"Updated '{field}'.")
    st.session_state.toast_message = label


def update_note(field, value):
    current = st.session_state.verify_decisions.get(field, {})
    st.session_state.verify_decisions[field] = {
        "decision": current.get("decision", ""),
        "note": value,
    }


def clear_decision(field):
    if field in st.session_state.verify_decisions:
        del st.session_state.verify_decisions[field]
    st.session_state.toast_message = f"Cleared decision for '{field}'."


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    render_sidebar_html(core_brand_html())

    st.markdown("---")

    render_sidebar_html('<div class="eyebrow">Workspace</div>')

    selected_theme = st.radio(
        "Appearance",
        ["Dark", "Light"],
        index=(0 if st.session_state.theme == "Dark" else 1),
        horizontal=True,
        label_visibility="collapsed",
    )

    if selected_theme != st.session_state.theme:
        st.session_state.theme = selected_theme
        st.rerun()

    st.markdown("---")

    render_sidebar_html('<div class="eyebrow">AI connection</div>')

    if not get_api_key():
        st.text_input(
            "Groq API key",
            type="password",
            key="manual_api_key",
            placeholder="gsk_...",
            help="Alternatively add GROQ_API_KEY in Streamlit Secrets.",
        )
    else:
        st.success("Groq API key detected")
        st.caption("Key loaded from Streamlit Secrets or environment.")

    st.caption(f"Model: `{MODEL_ID}`")
    st.caption(f"Vision: `{VISION_MODEL_ID}`")

    st.markdown("---")

    render_sidebar_html('<div class="eyebrow">Documents</div>')

    assistant_files = st.file_uploader(
        "Upload files for CORE Assistant",
        type=["pdf", "docx", "txt", "jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="assistant_uploads",
    )

    if st.button(
        "Process assistant documents",
        use_container_width=True,
        type="primary",
    ):
        if not assistant_files:
            st.warning("Choose at least one document first.")
        else:
            new_docs = {}
            with st.spinner("Reading your documents..."):
                for file in assistant_files:
                    try:
                        doc = extract_document(file)
                        new_docs[doc["name"]] = doc["text"]
                        if doc.get("ocr_pages"):
                            st.caption(
                                f"OCR used on {doc['ocr_pages']} page(s) of {doc['name']}."
                            )
                    except Exception as exc:
                        st.error(f"{file.name}: {exc}")

            if new_docs:
                st.session_state.documents = new_docs
                st.session_state.messages = []
                st.session_state.toast_message = (
                    f"{len(new_docs)} document(s) ready."
                )
                st.rerun()

    if st.session_state.documents:
        st.caption(
            f"{len(st.session_state.documents)} document(s) in assistant workspace"
        )
        for doc_name in st.session_state.documents:
            st.caption("• " + doc_name)

    st.markdown("---")
    st.caption("CORE v5.0  •  Metallic Edition")


# =========================================================
# MAIN HEADER
# =========================================================

render_html(
    core_brand_html(
        subtitle="INTELLIGENT DOCUMENT AI",
        subtitle_extra="Understand documents. Find answers. Verify details.",
    )
    + '<div class="hero">'
    '<div class="eyebrow">DOCUMENT INTELLIGENCE PLATFORM</div>'
    '<h1>Clarity at the core.</h1>'
    '<p>'
    'One workspace for document conversations, '
    'OCR, exact DOB checks, strict critical-field mismatches '
    'and human-in-the-loop verification.'
    '</p>'
    '</div>'
)


# =========================================================
# DASHBOARD METRICS
# =========================================================

m1, m2, m3 = st.columns(3)

with m1:
    render_html(
        '<div class="metric">'
        '<div class="metric-label">Assistant documents</div>'
        f'<div class="metric-value">{len(st.session_state.documents)}</div>'
        '</div>'
    )

with m2:
    render_html(
        '<div class="metric">'
        '<div class="metric-label">AI engine</div>'
        '<div class="metric-value" style="font-size:19px">Groq · GPT-OSS</div>'
        '</div>'
    )

with m3:
    verify_status = "Ready" if st.session_state.verify_report else "Awaiting files"
    render_html(
        '<div class="metric">'
        '<div class="metric-label">CORE Verify</div>'
        f'<div class="metric-value" style="font-size:19px">{verify_status}</div>'
        '</div>'
    )


# =========================================================
# TABS
# =========================================================

assistant_tab, verify_tab, about_tab = st.tabs(
    [
        "✦  CORE ASSISTANT",
        "◎  CORE VERIFY",
        "ABOUT CORE",
    ]
)


# =========================================================
# CORE ASSISTANT
# =========================================================

with assistant_tab:
    st.markdown("### Ask your documents")

    render_html(
        '<p class="muted">'
        'Ask questions across the documents you processed in the sidebar. '
        'CORE retrieves relevant passages before generating an answer.'
        '</p>'
    )

    if not st.session_state.documents:
        render_html(
            '<div class="panel">'
            '<span class="status-pill"><span class="pulse-dot"></span>'
            'WAITING FOR DOCUMENTS</span>'
            '<h3 style="margin-top:12px">Your workspace is ready.</h3>'
            '<p class="muted">'
            'Upload PDF, DOCX, TXT, JPG or PNG files in the sidebar, then select '
            '<b>Process assistant documents</b>. Scanned PDFs and images are OCR’d automatically.'
            '</p>'
            '</div>'
        )
    else:
        col_a, col_b = st.columns([3, 1])

        with col_a:
            st.caption("Documents currently available to CORE")

        with col_b:
            if st.button("Clear conversation", use_container_width=True):
                st.session_state.messages = []
                st.rerun()

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input("Ask anything about your documents...")

        if question:
            st.session_state.messages.append(
                {"role": "user", "content": question}
            )

            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("CORE is reading the relevant passages..."):
                    try:
                        context = retrieve_context(
                            question,
                            st.session_state.documents,
                            top_k=5,
                        )

                        prompt = f"""
Answer the user's question using the document context below.

Rules:
- Prioritize the supplied documents.
- Do not invent facts.
- If the answer is unavailable, say it was not found.
- Mention the source document name when useful.
- Be clear, concise and structured.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}
"""

                        answer = ask_groq(prompt)
                        st.markdown(answer)

                        st.session_state.messages.append(
                            {"role": "assistant", "content": answer}
                        )

                    except Exception as exc:
                        st.error(friendly_error(exc))


# =========================================================
# CORE VERIFY v5
# =========================================================

with verify_tab:
    st.markdown("### Cross-document & multi-record discrepancy inspector")

    render_html(
        '<p class="muted">'
        'Upload <b>two or more documents</b> to compare them side by side, '
        'or upload <b>one PDF/Image containing multiple student records</b> '
        'and CORE will split and compare them. '
        'DOB is compared as exact calendar dates; critical identifiers use strict mismatch rules.'
        '</p>'
    )

    verify_files = st.file_uploader(
        "Upload document(s) to compare",
        type=["pdf", "docx", "txt", "jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="verify_uploads",
    )

    mode = None
    authority_doc = None

    if verify_files:
        if len(verify_files) == 1:
            mode = "single_file_records"
            st.info(
                "1 file selected. CORE will extract every student/person record "
                "inside this file and compare them against each other."
            )
        else:
            mode = "multi_file"
            file_names = [f.name for f in verify_files]
            authority_choice = st.selectbox(
                "Authoritative document (source of truth)",
                ["None — compare all equally"] + file_names,
                index=0,
                help="Values from other documents are compared against this document.",
            )
            if authority_choice != "None — compare all equally":
                authority_doc = authority_choice

    verify_col1, verify_col2 = st.columns([1, 2])

    with verify_col1:
        run_verify = st.button(
            "Run CORE VERIFY",
            type="primary",
            use_container_width=True,
            disabled=(not verify_files),
        )

    with verify_col2:
        st.caption(
            "Supported: PDF, DOCX, TXT, JPG, PNG. "
            "Scanned files are OCR’d automatically."
        )

    if not verify_files:
        st.info(
            "Upload at least one file. If it contains multiple records (e.g. a student list), "
            "CORE will compare them. Otherwise upload two or more documents."
        )

    if run_verify:
        try:
            file_docs = []
            with st.spinner("Extracting text (with OCR when needed)..."):
                for file in verify_files:
                    file_docs.append(extract_document(file))

            extracted_map = {}
            progress = st.progress(0, text="Starting field extraction...")

            if mode == "single_file_records":
                doc = file_docs[0]
                progress.progress(30, text=f"Splitting records inside {doc['name']}...")
                records = extract_multiple_records(doc)

                for rec in records:
                    extracted_map[rec["name"]] = rec["fields"]

                progress.progress(100, text="Records extracted.")
                authority_doc = None

            else:
                for index, doc in enumerate(file_docs):
                    progress.progress(
                        (index + 1) / len(file_docs),
                        text=f"Analysing {doc['name']}...",
                    )
                    extracted_map[doc["name"]] = extract_single_document_fields(doc)

            progress.empty()

            comparison = compare_records(extracted_map, authority_doc)

            report = {
                "documents": list(extracted_map.keys()),
                "authority_document": authority_doc,
                "extracted_fields": extracted_map,
                "comparison": comparison,
                "mode": mode,
                "disclaimer": (
                    "CORE identifies text-level consistency differences only. "
                    "It does not authenticate documents or establish identity. "
                    "A qualified person must review the originals."
                ),
            }

            st.session_state.verify_report = report
            st.session_state.verify_decisions = {}
            st.session_state.verify_authority = authority_doc
            st.session_state.toast_message = "Verification analysis completed."
            st.rerun()

        except Exception as exc:
            st.error(friendly_error(exc))

    report = st.session_state.verify_report

    if report:
        st.markdown("---")

        if report.get("mode") == "single_file_records":
            render_html(
                '<div class="panel" style="border-color: var(--core-info);">'
                '<div class="eyebrow">SINGLE-FILE MULTI-RECORD MODE</div>'
                '<h3 style="margin-top:8px">Records split from one document</h3>'
                '<p class="muted">'
                'CORE extracted multiple student/person records from the single file '
                'and compared them against each other.'
                '</p>'
                '</div>'
            )

        if report.get("authority_document"):
            render_html(
                f'<div class="panel" style="border-color: var(--core-accent);">'
                f'<div class="eyebrow">AUTHORITATIVE SOURCE</div>'
                f'<h3 style="margin-top:8px">{html.escape(report["authority_document"])}</h3>'
                '<p class="muted">All other documents are compared against this source of truth.</p>'
                '</div>'
            )

        st.markdown("#### Verification summary")

        exact_count = sum(1 for r in report["comparison"] if r["Status"] == "exact")
        minor_count = sum(1 for r in report["comparison"] if r["Status"] == "minor")
        mismatch_count = sum(1 for r in report["comparison"] if r["Status"] == "mismatch")
        partial_count = sum(1 for r in report["comparison"] if r["Status"] == "partial")
        na_count = sum(1 for r in report["comparison"] if r["Status"] == "no_applicable")

        a, b, c, d = st.columns(4)

        with a:
            render_html(
                '<div class="metric">'
                '<div class="metric-label">Exact Match</div>'
                f'<div class="metric-value" style="color:{C["success"]}">{exact_count}</div>'
                '</div>'
            )
        with b:
            render_html(
                '<div class="metric">'
                '<div class="metric-label">Minor Variation</div>'
                f'<div class="metric-value" style="color:{C["warning"]}">{minor_count}</div>'
                '</div>'
            )
        with c:
            render_html(
                '<div class="metric">'
                '<div class="metric-label">Critical Mismatch</div>'
                f'<div class="metric-value" style="color:{C["danger"]}">{mismatch_count}</div>'
                '</div>'
            )
        with d:
            render_html(
                '<div class="metric">'
                '<div class="metric-label">Partial / Missing</div>'
                f'<div class="metric-value" style="color:{C["info"]}">{partial_count + na_count}</div>'
                '</div>'
            )

        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

        # LIVE decision counters
        decisions = st.session_state.verify_decisions
        accepted = sum(1 for v in decisions.values() if v.get("decision") == "accepted")
        flagged = sum(1 for v in decisions.values() if v.get("decision") == "flagged")
        rejected = sum(1 for v in decisions.values() if v.get("decision") == "rejected")

        flagged_fields = [
            r["Field"] for r in report["comparison"]
            if r["Status"] in ("minor", "mismatch", "partial")
        ]
        pending = max(0, len(flagged_fields) - len(decisions))

        st.markdown("##### Live inspector counters")
        h1, h2, h3, h4 = st.columns(4)

        with h1:
            render_html(
                '<div class="metric">'
                '<div class="metric-label">Accepted</div>'
                f'<div class="metric-value" style="color:{C["success"]}">{accepted}</div>'
                '</div>'
            )
        with h2:
            render_html(
                '<div class="metric">'
                '<div class="metric-label">Flagged</div>'
                f'<div class="metric-value" style="color:{C["warning"]}">{flagged}</div>'
                '</div>'
            )
        with h3:
            render_html(
                '<div class="metric">'
                '<div class="metric-label">Rejected</div>'
                f'<div class="metric-value" style="color:{C["danger"]}">{rejected}</div>'
                '</div>'
            )
        with h4:
            render_html(
                '<div class="metric">'
                '<div class="metric-label">Pending</div>'
                f'<div class="metric-value">{pending}</div>'
                '</div>'
            )

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        def status_label(status):
            return {
                "exact": ("Exact Match", "exact", "✓"),
                "minor": ("Minor Variation", "minor", "≈"),
                "mismatch": ("Critical Mismatch", "mismatch", "✕"),
                "partial": ("Partial / Incomplete", "partial", "◐"),
                "no_applicable": ("No Applicable", "na", "—"),
            }.get(status, ("Unknown", "na", "?"))

        for idx, row in enumerate(report["comparison"]):
            field = row["Field"]
            status = row["Status"]
            is_critical = row.get("Critical", False)
            label, badge_class, icon = status_label(status)

            expanded_default = status in ("mismatch", "minor")

            crit_tag = "  ·  CRITICAL" if is_critical else ""

            with st.expander(
                f"{icon}  {field}{crit_tag}  ·  {label}",
                expanded=expanded_default,
            ):
                render_html(
                    f'<span class="badge {badge_class}">{icon} {html.escape(label)}</span>'
                    + (
                        ' <span class="badge mismatch" style="margin-left:8px;">CRITICAL FIELD</span>'
                        if is_critical else ""
                    )
                )

                if report.get("authority_document"):
                    auth_val = row.get("AuthorityValue")
                    if auth_val:
                        render_html(
                            '<div style="margin-top:12px;">'
                            f'<div class="eyebrow">SOURCE OF TRUTH VALUE</div>'
                            f'<div class="diff-chip" style="margin-top:8px;">'
                            f'<span class="doc-name">'
                            f'📄 {html.escape(report["authority_document"])}'
                            f'</span>'
                            f'<span style="font-size:15px;font-weight:800;">'
                            f'{html.escape(auth_val)}'
                            f'</span>'
                            f'</div>'
                            '</div>'
                        )

                render_html(
                    '<div class="diff-box">'
                    '<div class="eyebrow">VALUES ACROSS DOCUMENTS / RECORDS</div>'
                    '</div>'
                )

                values = row["Values"]

                for doc_name, value in values:
                    render_html(
                        '<div class="diff-chip" style="display:flex;margin-bottom:8px;">'
                        f'<span class="doc-name">📄 {html.escape(doc_name)}</span>'
                        f'<span style="font-size:15px;">'
                        f'{html.escape(value) if value else "<i>Not found</i>"}'
                        f'</span>'
                        '</div>'
                    )

                # Side-by-side aligned character diff
                if status in ("minor", "mismatch"):
                    present = [(n, v) for n, v in values if v]
                    if len(present) >= 2:
                        if report.get("authority_document"):
                            auth_val = row.get("AuthorityValue") or ""
                            base_name = report["authority_document"]
                            others = [
                                (n, v) for n, v in present
                                if n != base_name and v
                            ]
                            for other_name, other_val in others:
                                render_html(
                                    '<div class="diff-box">'
                                    f'<div class="eyebrow">ALIGNED DIFF: '
                                    f'{html.escape(base_name)} ↔ {html.escape(other_name)}'
                                    f'</div>'
                                    f'{side_by_side_diff_html(base_name, auth_val, other_name, other_val)}'
                                    '</div>'
                                )
                        else:
                            base_name, base_val = present[0]
                            for other_name, other_val in present[1:]:
                                render_html(
                                    '<div class="diff-box">'
                                    f'<div class="eyebrow">ALIGNED DIFF: '
                                    f'{html.escape(base_name)} ↔ {html.escape(other_name)}'
                                    f'</div>'
                                    f'{side_by_side_diff_html(base_name, base_val, other_name, other_val)}'
                                    '</div>'
                                )

                if row.get("Explanation"):
                    render_html(
                        '<div class="diff-box">'
                        '<div class="eyebrow">WHY THIS WAS FLAGGED</div>'
                        f'<div style="margin-top:8px;font-size:13.5px;color:var(--core-muted);">'
                        f'{html.escape(row["Explanation"])}'
                        f'</div>'
                        '</div>'
                    )

                # Inspector decision controls
                if status in ("minor", "mismatch", "partial"):
                    render_html(
                        '<div style="margin-top:14px;">'
                        '<div class="eyebrow">INSPECTOR DECISION</div>'
                        '</div>'
                    )

                    current = st.session_state.verify_decisions.get(field, {})

                    c1, c2, c3 = st.columns(3)

                    with c1:
                        st.button(
                            "✅ Accept as Valid",
                            key=f"dec_{idx}_{field}_accept",
                            use_container_width=True,
                            on_click=set_decision,
                            args=(field, "accepted"),
                        )

                    with c2:
                        st.button(
                            "⚠️ Flag for Review",
                            key=f"dec_{idx}_{field}_flag",
                            use_container_width=True,
                            on_click=set_decision,
                            args=(field, "flagged"),
                        )

                    with c3:
                        st.button(
                            "❌ Reject / Discrepancy",
                            key=f"dec_{idx}_{field}_reject",
                            use_container_width=True,
                            on_click=set_decision,
                            args=(field, "rejected"),
                        )

                    st.text_input(
                        "Inspector note (optional)",
                        value=current.get("note", ""),
                        key=f"note_{idx}_{field}",
                        placeholder="e.g., '.s' is a legitimate surname initial.",
                        on_change=update_note,
                        args=(field, st.session_state.get(f"note_{idx}_{field}", "")),
                    )

                    if current.get("decision"):
                        decision_text = {
                            "accepted": "✅ Accepted as valid",
                            "flagged": "⚠️ Flagged for review",
                            "rejected": "❌ Rejected as discrepancy",
                        }.get(current["decision"], current["decision"])

                        render_html(
                            f'<div class="status-pill" style="margin-top:8px;">'
                            f'{html.escape(decision_text)}'
                            f'</div>'
                        )

                        if st.button(
                            "↺ Clear decision",
                            key=f"clear_{idx}_{field}",
                            on_click=clear_decision,
                            args=(field,),
                        ):
                            pass

        st.warning(report["disclaimer"])

        export_report = dict(report)
        export_report["inspector_decisions"] = st.session_state.verify_decisions

        report_json = json.dumps(
            export_report, indent=2, ensure_ascii=False
        )

        st.download_button(
            "Download verification report (JSON)",
            data=report_json,
            file_name="core_verification_report.json",
            mime="application/json",
            use_container_width=True,
        )


# =========================================================
# ABOUT CORE
# =========================================================

with about_tab:
    st.markdown("### Built around your documents.")

    left, right = st.columns(2)

    with left:
        render_html(
            '<div class="panel">'
            '<div class="eyebrow">01 / ASSISTANT</div>'
            '<h3>CORE Assistant</h3>'
            '<p class="muted">'
            'Retrieval-augmented question answering. CORE searches relevant '
            'document passages and uses AI to form an answer grounded in those passages. '
            'Scanned PDFs and images are OCR’d automatically.'
            '</p>'
            '</div>'
        )

    with right:
        render_html(
            '<div class="panel">'
            '<div class="eyebrow">02 / DISCREPANCY INSPECTOR</div>'
            '<h3>CORE Verify</h3>'
            '<p class="muted">'
            'Compares multiple documents or multi-record single files. '
            'DOB is checked as exact calendar dates, critical identifiers use strict mismatch rules, '
            'character diffs are aligned side by side, and inspector decisions update counters live.'
            '</p>'
            '</div>'
        )

    st.info(
        "Important: CORE is an assistance tool. "
        "Text extraction, OCR and matching can make mistakes. "
        "It does not determine whether a document is genuine. "
        "Results should always be reviewed by a person against the original documents."
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

render_html(
    f'<p style="text-align:center;color:{C["muted"]};font-size:12px">'
    'CORE  •  Intelligent Document AI  •  Metallic Edition v5.0'
    '</p>'
)


# =========================================================
# TOAST
# =========================================================

if st.session_state.get("toast_message"):
    render_html(
        f'<div class="core-toast">'
        f'{html.escape(st.session_state.toast_message)}'
        f'</div>'
    )
    st.session_state.toast_message = ""
