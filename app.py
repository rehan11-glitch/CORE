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
import numpy as np
from groq import Groq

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
# THEME SYSTEM
# =========================================================

DARK = st.session_state.theme == "Dark"

if DARK:
    C = {
        "bg": "#101113",
        "panel": "#191B1F",
        "panel2": "#202329",
        "text": "#F5F5F2",
        "muted": "#A4A7AE",
        "line": "#30343B",
        "accent": "#FF7A1A",
        "accent2": "#FF9B4A",
        "input": "#15171A",
        "soft": "#2A211B",
        "success": "#39C98A",
        "danger": "#FF6868",
        "warning": "#F5A524",
        "info": "#60A5FA",
    }
else:
    C = {
        "bg": "#F5F5F2",
        "panel": "#FFFFFF",
        "panel2": "#F0F1F2",
        "text": "#191A1C",
        "muted": "#6F737A",
        "line": "#E2E4E7",
        "accent": "#F26A13",
        "accent2": "#D95708",
        "input": "#FFFFFF",
        "soft": "#FFF0E5",
        "success": "#16885B",
        "danger": "#D94848",
        "warning": "#B7791F",
        "info": "#2563EB",
    }


STYLE_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {{
    --core-bg: {C['bg']};
    --core-panel: {C['panel']};
    --core-panel2: {C['panel2']};
    --core-text: {C['text']};
    --core-muted: {C['muted']};
    --core-line: {C['line']};
    --core-accent: {C['accent']};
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

[data-testid="stHeader"] {{
    background: transparent;
}}

[data-testid="stSidebar"] {{
    background: var(--core-panel);
    border-right: 1px solid var(--core-line);
}}

.block-container {{
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}}

h1, h2, h3 {{
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--core-text) !important;
}}

p, label, li {{
    color: var(--core-text);
}}

.core-brand {{
    display: flex;
    align-items: center;
    gap: 14px;
    margin: 4px 0 8px 0;
}}

.core-mark {{
    width: 54px;
    height: 54px;
    border-radius: 17px;
    background: var(--core-accent);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 8px 26px rgba(242,106,19,.23);
    flex-shrink: 0;
    transition: transform .35s cubic-bezier(.22,1,.36,1),
                box-shadow .35s ease;
}}

.core-mark:hover {{
    transform: translateY(-2px) rotate(-3deg) scale(1.04);
    box-shadow: 0 14px 34px rgba(242,106,19,.35);
}}

.core-wordmark {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 34px;
    line-height: 1;
    font-weight: 700;
    letter-spacing: -1.8px;
    color: var(--core-text);
}}

.core-subtitle {{
    color: var(--core-muted);
    font-size: 13px;
    margin-top: 5px;
}}

.eyebrow {{
    font-size: 11px;
    letter-spacing: 2px;
    text-transform: uppercase;
    font-weight: 800;
    color: var(--core-accent);
}}

.hero {{
    background: linear-gradient(135deg, var(--core-panel), var(--core-panel2));
    border: 1px solid var(--core-line);
    border-radius: 24px;
    padding: 26px 28px;
    margin: 16px 0 22px 0;
    position: relative;
    overflow: hidden;
    animation: fadeSlideUp .6s cubic-bezier(.22,1,.36,1) both;
}}

.hero::after {{
    content: "";
    position: absolute;
    top: 0;
    right: -40%;
    width: 60%;
    height: 100%;
    background: radial-gradient(circle at right,
        rgba(255,122,26,.14), transparent 65%);
    pointer-events: none;
}}

.hero h1 {{
    font-size: 30px;
    margin: 7px 0 6px 0;
}}

.hero p {{
    color: var(--core-muted);
    margin: 0;
    font-size: 14px;
}}

.metric {{
    background: var(--core-panel);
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
        rgba(255,255,255,.35) 50%,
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

[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {{
    background: var(--core-input);
    color: var(--core-text);
    border: 1px solid var(--core-line);
    border-radius: 10px;
    transition: border-color .2s ease, box-shadow .2s ease;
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
    box-shadow: 0 12px 32px rgba(0,0,0,.35);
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

.char-add {{
    background: rgba(57,201,138,.22);
    color: var(--core-success);
    padding: 0 3px;
    border-radius: 4px;
    font-weight: 800;
}}

.char-del {{
    background: rgba(255,104,104,.22);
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
# CORE LOGO
# =========================================================

def logo_svg():
    return (
        '<svg width="34" height="34" viewBox="0 0 64 64" fill="none" '
        'xmlns="http://www.w3.org/2000/svg">'
        '<path d="M47.5 17.5C43.4 13.4 38.1 11 31.8 11C19.9 11 11 20.1 11 32'
        'S19.9 53 31.8 53C38.1 53 43.4 50.6 47.5 46.5" '
        'stroke="white" stroke-width="8" stroke-linecap="round"/>'
        '<path d="M35 32H52" stroke="white" stroke-width="8" stroke-linecap="round"/>'
        '</svg>'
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
# CORE VERIFY v4.1 — MULTI-DOC & SINGLE-FILE MULTI-RECORD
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
    """
    Used when a single uploaded file contains multiple records (e.g., a student list PDF).
    Asks the model to split it into multiple JSON objects.
    """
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
- Preserve names exactly as written.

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


def normalize_value(value):
    value = str(value or "").strip().lower()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[^\w@.+\-/ ]", "", value)
    return value


def tokenize_name(value):
    return [t for t in re.split(r"[\s.\-_]+", normalize_value(value)) if t]


def analyze_pair(val_a: str, val_b: str):
    na = normalize_value(val_a)
    nb = normalize_value(val_b)

    if not na or not nb:
        return ("partial", "One document is missing this field.", 0.0, None)

    if na == nb:
        return ("exact", "Values match exactly after normalization.", 1.0, None)

    ratio = difflib.SequenceMatcher(None, na, nb).ratio()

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
    elif len(shared) >= 1 and ratio >= 0.75:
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
    return (status, explanation, ratio, (val_a, val_b))


def inline_char_diff(a: str, b: str) -> str:
    matcher = difflib.SequenceMatcher(None, a, b)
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


def compare_records(extracted_map, authority_doc=None):
    if len(extracted_map) < 2:
        raise ValueError("At least two records/documents are required to compare.")

    rows = []

    for field in VERIFY_FIELDS:
        values = [
            (doc_name, details.get(field, "").strip())
            for doc_name, details in extracted_map.items()
        ]

        present = [(name, value) for name, value in values if value]

        if not present:
            rows.append({
                "Field": field.replace("_", " ").title(),
                "Status": "no_applicable",
                "Values": values,
                "Explanation": "No document contains this field.",
                "AuthorityValue": None,
                "AuthorityStatus": None,
            })
            continue

        if len(present) < len(values):
            norm_vals = {normalize_value(v) for _, v in present}
            if len(norm_vals) == 1:
                status = "partial"
                explanation = (
                    f"Present in {len(present)} of {len(values)} records/documents with the same value. "
                    "Some records do not contain this field."
                )
            else:
                status = "mismatch"
                explanation = (
                    f"Present in {len(present)} of {len(values)} records/documents, "
                    "and the values themselves differ."
                )
        else:
            unique_norm = {normalize_value(v) for _, v in present}

            if len(unique_norm) == 1:
                status = "exact"
                explanation = "All records contain the same value."
            else:
                base_doc, base_val = present[0]
                worst_status = "exact"
                explanations = []

                for other_doc, other_val in present[1:]:
                    s, exp, _, _ = analyze_pair(base_val, other_val)
                    if s == "mismatch":
                        worst_status = "mismatch"
                    elif s == "minor" and worst_status == "exact":
                        worst_status = "minor"
                    explanations.append(f"{base_doc} vs {other_doc}: {exp}")

                status = worst_status
                explanation = " | ".join(explanations)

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
                    s, _, _, _ = analyze_pair(authority_value, val)
                    if s == "mismatch":
                        worst = "mismatch"
                        break
                    if s == "minor":
                        worst = "minor"
                authority_status = worst
            else:
                authority_status = "missing_in_authority"

        rows.append({
            "Field": field.replace("_", " ").title(),
            "Status": status,
            "Values": values,
            "Explanation": explanation,
            "AuthorityValue": authority_value,
            "AuthorityStatus": authority_status,
        })

    return rows


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    render_sidebar_html(
        '<div class="core-brand">'
        f'<div class="core-mark">{logo_svg()}</div>'
        '<div>'
        '<div class="core-wordmark">CORE</div>'
        '<div class="core-subtitle">INTELLIGENT DOCUMENT AI</div>'
        '</div>'
        '</div>'
    )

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
    st.caption("CORE v4.1  •  OCR + Multi-Record Verify")


# =========================================================
# MAIN HEADER
# =========================================================

render_html(
    '<div class="core-brand">'
    f'<div class="core-mark">{logo_svg()}</div>'
    '<div>'
    '<div class="core-wordmark">CORE</div>'
    '<div class="core-subtitle">'
    'Understand documents. Find answers. Verify details.'
    '</div>'
    '</div>'
    '</div>'
    '<div class="hero">'
    '<div class="eyebrow">DOCUMENT INTELLIGENCE PLATFORM</div>'
    '<h1>Clarity at the core.</h1>'
    '<p>'
    'One workspace for document conversations, '
    'OCR, discrepancy detection and human-in-the-loop verification.'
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
# CORE VERIFY v4.1
# =========================================================

with verify_tab:
    st.markdown("### Cross-document & multi-record discrepancy inspector")

    render_html(
        '<p class="muted">'
        'Upload <b>two or more documents</b> to compare them side by side, '
        'or upload <b>one PDF/Image that contains multiple student records</b> '
        'and CORE will split the records and compare them against each other. '
        'Detects exact matches, minor spelling/initial variations and critical mismatches.'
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
                help="Values from other documents will be compared against this document. "
                     "Example: choose the Birth Certificate or Passport as the source of truth.",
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

        exact_count = sum(
            1 for row in report["comparison"] if row["Status"] == "exact"
        )
        minor_count = sum(
            1 for row in report["comparison"] if row["Status"] == "minor"
        )
        mismatch_count = sum(
            1 for row in report["comparison"] if row["Status"] == "mismatch"
        )
        partial_count = sum(
            1 for row in report["comparison"] if row["Status"] == "partial"
        )
        na_count = sum(
            1 for row in report["comparison"] if row["Status"] == "no_applicable"
        )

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
            label, badge_class, icon = status_label(status)

            expanded_default = status in ("mismatch", "minor")

            with st.expander(
                f"{icon}  {field}  ·  {label}",
                expanded=expanded_default,
            ):
                render_html(
                    f'<span class="badge {badge_class}">{icon} {html.escape(label)}</span>'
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

                if status in ("minor", "mismatch"):
                    present = [(name, val) for name, val in values if val]

                    if len(present) >= 2:
                        if report.get("authority_document"):
                            auth_val = row.get("AuthorityValue") or ""
                            base_name = report["authority_document"]
                            others = [
                                (n, v) for n, v in present
                                if n != base_name and v
                            ]

                            for other_name, other_val in others:
                                diff_html = inline_char_diff(auth_val, other_val)
                                render_html(
                                    '<div class="diff-box">'
                                    f'<div class="eyebrow">'
                                    f'CHARACTER DIFF: {html.escape(base_name)} → {html.escape(other_name)}'
                                    f'</div>'
                                    f'<div style="margin-top:8px;font-size:15px;">'
                                    f'{diff_html}'
                                    f'</div>'
                                    '</div>'
                                )
                        else:
                            base_name, base_val = present[0]
                            for other_name, other_val in present[1:]:
                                diff_html = inline_char_diff(base_val, other_val)
                                render_html(
                                    '<div class="diff-box">'
                                    f'<div class="eyebrow">'
                                    f'CHARACTER DIFF: {html.escape(base_name)} → {html.escape(other_name)}'
                                    f'</div>'
                                    f'<div style="margin-top:8px;font-size:15px;">'
                                    f'{diff_html}'
                                    f'</div>'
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

                if status in ("minor", "mismatch", "partial"):
                    render_html(
                        '<div style="margin-top:14px;">'
                        '<div class="eyebrow">INSPECTOR DECISION</div>'
                        '</div>'
                    )

                    key_prefix = f"dec_{idx}_{field}"
                    current = st.session_state.verify_decisions.get(field, {})

                    c1, c2, c3 = st.columns(3)

                    with c1:
                        if st.button(
                            "✅ Accept as Valid",
                            key=f"{key_prefix}_accept",
                            use_container_width=True,
                        ):
                            st.session_state.verify_decisions[field] = {
                                "decision": "accepted",
                                "note": current.get("note", ""),
                            }
                            st.session_state.toast_message = (
                                f"Marked '{field}' as accepted."
                            )
                            st.rerun()

                    with c2:
                        if st.button(
                            "⚠️ Flag for Review",
                            key=f"{key_prefix}_flag",
                            use_container_width=True,
                        ):
                            st.session_state.verify_decisions[field] = {
                                "decision": "flagged",
                                "note": current.get("note", ""),
                            }
                            st.session_state.toast_message = (
                                f"Flagged '{field}' for review."
                            )
                            st.rerun()

                    with c3:
                        if st.button(
                            "❌ Reject / Discrepancy",
                            key=f"{key_prefix}_reject",
                            use_container_width=True,
                        ):
                            st.session_state.verify_decisions[field] = {
                                "decision": "rejected",
                                "note": current.get("note", ""),
                            }
                            st.session_state.toast_message = (
                                f"Rejected '{field}' as a discrepancy."
                            )
                            st.rerun()

                    note = st.text_input(
                        "Inspector note (optional)",
                        value=current.get("note", ""),
                        key=f"{key_prefix}_note",
                        placeholder="e.g., '.s' is a legitimate surname initial. Verified against birth certificate.",
                    )

                    if note != current.get("note", ""):
                        st.session_state.verify_decisions[field] = {
                            "decision": current.get("decision", ""),
                            "note": note,
                        }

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

        st.markdown("---")
        st.markdown("#### Human-in-the-loop summary")

        decisions = st.session_state.verify_decisions

        accepted = sum(
            1 for d in decisions.values() if d.get("decision") == "accepted"
        )
        flagged = sum(
            1 for d in decisions.values() if d.get("decision") == "flagged"
        )
        rejected = sum(
            1 for d in decisions.values() if d.get("decision") == "rejected"
        )
        pending = len(report["comparison"]) - len(decisions)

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

        st.warning(report["disclaimer"])

        export_report = dict(report)
        export_report["inspector_decisions"] = decisions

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
            'Works in two modes: compare multiple documents against each other, '
            'or upload one student-list PDF and compare all records inside it. '
            'Shows character-level diffs and lets a human inspector accept, flag or reject findings.'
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
    'CORE  •  Intelligent Document AI  •  '
    'Powered by Streamlit, Groq and semantic retrieval'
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
