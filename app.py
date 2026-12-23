import streamlit as st
import fitz
import hashlib
import json
import re
import html
import os
import numpy as np

from sentence_transformers import SentenceTransformer
from groq import Groq

try:
    from docx import Document
except ImportError:
    Document = None


# =====================================================
# 1. CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="CORE | Intelligent Document AI",
    page_icon="🟠",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

if "messages" not in st.session_state:
    st.session_state.messages = []

if "documents" not in st.session_state:
    st.session_state.documents = []

if "verify_report" not in st.session_state:
    st.session_state.verify_report = None


# =====================================================
# 2. API CONFIGURATION
# =====================================================

def get_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY")


def get_client():
    key = get_api_key()
    if not key:
        return None
    return Groq(api_key=key)


# =====================================================
# 3. EMBEDDED CORE LOGO
# =====================================================

CORE_LOGO = """
<svg width="72" height="72" viewBox="0 0 100 100"
xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="coreGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#FB923C"/>
      <stop offset="100%" stop-color="#EA580C"/>
    </linearGradient>
    <filter id="coreShadow" x="-30%" y="-30%" width="160%" height="160%">
      <feDropShadow dx="0" dy="4" stdDeviation="6" flood-color="#F97316" flood-opacity="0.35"/>
    </filter>
  </defs>
  <rect width="100" height="100" rx="26" fill="url(#coreGrad)" filter="url(#coreShadow)"/>
  <path d="M68 29
           C58 18 39 19 27 32
           C12 49 20 76 41 82
           C52 86 64 81 71 72"
        stroke="white" stroke-width="11" fill="none" stroke-linecap="round"/>
  <circle cx="68" cy="50" r="7" fill="white"/>
</svg>
"""


# =====================================================
# 4. THEME TOKENS
# =====================================================

dark = st.session_state.theme == "Dark"

if dark:
    bg          = "#0E1013"
    bg_elev     = "#15181C"
    card        = "#1A1E23"
    card_soft   = "#20252B"
    text        = "#F5F5F4"
    text_dim    = "#D4D4D8"
    muted       = "#8B8F98"
    border      = "#2A2F36"
    border_soft = "#22272D"
    accent      = "#F97316"
    accent_soft = "rgba(249,115,22,0.12)"
    success     = "#22C55E"
    danger      = "#EF4444"
    warning     = "#F59E0B"
    shadow      = "0 8px 30px rgba(0,0,0,0.45)"
    shadow_sm   = "0 2px 8px rgba(0,0,0,0.35)"
else:
    bg          = "#F6F7F9"
    bg_elev     = "#FFFFFF"
    card        = "#FFFFFF"
    card_soft   = "#F1F3F6"
    text        = "#18181B"
    text_dim    = "#3F3F46"
    muted       = "#71717A"
    border      = "#E4E4E7"
    border_soft = "#EFEFF2"
    accent      = "#F97316"
    accent_soft = "rgba(249,115,22,0.10)"
    success     = "#16A34A"
    danger      = "#DC2626"
    warning     = "#D97706"
    shadow      = "0 8px 30px rgba(24,24,27,0.08)"
    shadow_sm   = "0 2px 8px rgba(24,24,27,0.06)"


# =====================================================
# 5. GLOBAL STYLES
# =====================================================

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=JetBrains+Mono:wght@500&display=swap');

:root {{
    --bg: {bg};
    --bg-elev: {bg_elev};
    --card: {card};
    --card-soft: {card_soft};
    --text: {text};
    --text-dim: {text_dim};
    --muted: {muted};
    --border: {border};
    --border-soft: {border_soft};
    --accent: {accent};
    --accent-soft: {accent_soft};
    --success: {success};
    --danger: {danger};
    --warning: {warning};
    --shadow: {shadow};
    --shadow-sm: {shadow_sm};
}}

* {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}}

.stApp {{
    background: var(--bg);
    color: var(--text);
}}

/* Subtle radial glow behind the app */
.stApp::before {{
    content: "";
    position: fixed;
    top: -200px;
    right: -200px;
    width: 600px;
    height: 600px;
    background: radial-gradient(circle, rgba(249,115,22,0.10), transparent 70%);
    pointer-events: none;
    z-index: 0;
}}

/* Sidebar */
section[data-testid="stSidebar"] {{
    background: var(--bg-elev);
    border-right: 1px solid var(--border);
}}

section[data-testid="stSidebar"] > div {{
    padding-top: 1.5rem;
}}

/* Headings */
h1, h2, h3, h4 {{
    color: var(--text);
    letter-spacing: -0.02em;
    font-weight: 700;
}}

p, label, span {{
    color: var(--text-dim);
}}

/* Primary buttons */
.stButton > button {{
    background: linear-gradient(135deg, #FB923C 0%, #F97316 50%, #EA580C 100%);
    color: white;
    border: none;
    border-radius: 12px;
    font-weight: 700;
    font-size: 0.92rem;
    letter-spacing: 0.02em;
    min-height: 46px;
    padding: 0 22px;
    box-shadow: 0 4px 14px rgba(249,115,22,0.35);
    transition: all 0.2s ease;
}}

.stButton > button:hover {{
    transform: translateY(-1px);
    box-shadow: 0 8px 22px rgba(249,115,22,0.45);
    background: linear-gradient(135deg, #FB923C 0%, #F97316 60%, #EA580C 100%);
    color: white;
}}

.stButton > button:active {{
    transform: translateY(0);
}}

/* File uploader */
[data-testid="stFileUploader"] {{
    border: 1.5px dashed var(--border);
    border-radius: 16px;
    padding: 14px;
    background: var(--card);
    transition: all 0.25s ease;
}}

[data-testid="stFileUploader"]:hover {{
    border-color: var(--accent);
    background: var(--accent-soft);
}}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {{
    gap: 8px;
    background: var(--card);
    padding: 6px;
    border-radius: 14px;
    border: 1px solid var(--border);
    width: fit-content;
}}

.stTabs [data-baseweb="tab"] {{
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 600;
    color: var(--muted);
    background: transparent;
    border: none;
}}

.stTabs [aria-selected="true"] {{
    color: white !important;
    background: linear-gradient(135deg, #FB923C, #F97316) !important;
    box-shadow: 0 4px 12px rgba(249,115,22,0.35);
}}

.stTabs [data-baseweb="tab-highlight"] {{
    display: none;
}}

/* Chat input */
[data-testid="stChatInput"] {{
    border-radius: 16px;
    border: 1px solid var(--border);
    background: var(--card);
}}

[data-testid="stChatInput"]:focus-within {{
    border-color: var(--accent);
    box-shadow: 0 0 0 3px var(--accent-soft);
}}

/* Metrics */
[data-testid="stMetric"] {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: var(--shadow-sm);
}}

[data-testid="stMetricLabel"] {{
    color: var(--muted) !important;
    font-weight: 600;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}}

[data-testid="stMetricValue"] {{
    color: var(--text) !important;
    font-weight: 800;
    font-size: 2rem;
}}

/* Container with border (report rows) */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background: var(--card);
    border: 1px solid var(--border) !important;
    border-radius: 16px !important;
    box-shadow: var(--shadow-sm);
    transition: all 0.2s ease;
}}

[data-testid="stVerticalBlockBorderWrapper"]:hover {{
    border-color: var(--accent) !important;
    box-shadow: var(--shadow);
}}

/* Alerts */
[data-testid="stAlert"] {{
    border-radius: 14px;
    border: none;
}}

/* Progress bar */
.stProgress > div > div > div > div {{
    background: linear-gradient(90deg, #FB923C, #F97316);
}}

/* Divider */
hr {{
    border-color: var(--border);
    opacity: 0.6;
}}

/* Scrollbar */
::-webkit-scrollbar {{
    width: 8px;
    height: 8px;
}}
::-webkit-scrollbar-track {{
    background: transparent;
}}
::-webkit-scrollbar-thumb {{
    background: var(--border);
    border-radius: 8px;
}}
::-webkit-scrollbar-thumb:hover {{
    background: var(--accent);
}}

/* ---------- Custom Components ---------- */

.core-hero {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 28px 32px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 24px;
    box-shadow: var(--shadow);
    margin-bottom: 24px;
    position: relative;
    overflow: hidden;
}}

.core-hero::after {{
    content: "";
    position: absolute;
    top: 0;
    right: 0;
    width: 300px;
    height: 100%;
    background: radial-gradient(circle at right, rgba(249,115,22,0.12), transparent 70%);
    pointer-events: none;
}}

.core-hero-left {{
    display: flex;
    align-items: center;
    gap: 18px;
    z-index: 1;
}}

.core-title {{
    font-size: 42px;
    font-weight: 900;
    letter-spacing: -2px;
    line-height: 1;
    color: var(--text);
}}

.core-title .orange {{
    color: var(--accent);
}}

.core-subtitle {{
    color: var(--muted);
    font-size: 11px;
    letter-spacing: 4px;
    font-weight: 600;
    margin-top: 6px;
}}

.core-pill {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 8px 14px;
    background: var(--accent-soft);
    border: 1px solid rgba(249,115,22,0.25);
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    color: var(--accent);
    z-index: 1;
}}

.core-pill .dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--success);
    box-shadow: 0 0 8px var(--success);
    animation: pulse 2s infinite;
}}

@keyframes pulse {{
    0%, 100% {{ opacity: 1; }}
    50% {{ opacity: 0.5; }}
}}

.section-title {{
    font-size: 22px;
    font-weight: 800;
    letter-spacing: -0.5px;
    color: var(--text);
    margin-bottom: 4px;
}}

.section-desc {{
    color: var(--muted);
    font-size: 14px;
    margin-bottom: 20px;
}}

/* Chat bubbles */
.chat-row {{
    display: flex;
    gap: 12px;
    margin-bottom: 16px;
    animation: fadeIn 0.3s ease;
}}

@keyframes fadeIn {{
    from {{ opacity: 0; transform: translateY(6px); }}
    to {{ opacity: 1; transform: translateY(0); }}
}}

.chat-row.user {{
    flex-direction: row-reverse;
}}

.chat-avatar {{
    width: 36px;
    height: 36px;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
    flex-shrink: 0;
    font-weight: 700;
}}

.chat-avatar.user {{
    background: var(--card-soft);
    border: 1px solid var(--border);
    color: var(--text);
}}

.chat-avatar.assistant {{
    background: linear-gradient(135deg, #FB923C, #F97316);
    color: white;
    box-shadow: 0 4px 12px rgba(249,115,22,0.35);
}}

.chat-bubble {{
    max-width: 75%;
    padding: 14px 18px;
    border-radius: 16px;
    font-size: 14.5px;
    line-height: 1.6;
    box-shadow: var(--shadow-sm);
}}

.chat-bubble.user {{
    background: linear-gradient(135deg, #FB923C, #F97316);
    color: white;
    border-bottom-right-radius: 4px;
}}

.chat-bubble.assistant {{
    background: var(--card);
    border: 1px solid var(--border);
    color: var(--text);
    border-bottom-left-radius: 4px;
}}

/* Empty state */
.empty-state {{
    text-align: center;
    padding: 60px 20px;
    background: var(--card);
    border: 1px dashed var(--border);
    border-radius: 20px;
    margin-top: 20px;
}}

.empty-state .icon {{
    font-size: 48px;
    margin-bottom: 12px;
    opacity: 0.9;
}}

.empty-state .title {{
    font-size: 18px;
    font-weight: 700;
    color: var(--text);
    margin-bottom: 6px;
}}

.empty-state .subtitle {{
    font-size: 14px;
    color: var(--muted);
}}

/* Report field card */
.report-field {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 14px;
    box-shadow: var(--shadow-sm);
    transition: all 0.2s ease;
}}

.report-field:hover {{
    border-color: var(--accent);
    box-shadow: var(--shadow);
}}

.report-field-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 12px;
}}

.report-field-name {{
    font-size: 15px;
    font-weight: 700;
    color: var(--text);
}}

.status-badge {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.02em;
}}

.status-badge.verified {{
    background: rgba(34,197,94,0.12);
    color: {success};
    border: 1px solid rgba(34,197,94,0.3);
}}

.status-badge.mismatch {{
    background: rgba(239,68,68,0.12);
    color: {danger};
    border: 1px solid rgba(239,68,68,0.3);
}}

.status-badge.na {{
    background: rgba(245,158,11,0.12);
    color: {warning};
    border: 1px solid rgba(245,158,11,0.3);
}}

.report-explanation {{
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 12px;
}}

.value-chip {{
    display: inline-block;
    padding: 8px 14px;
    background: var(--card-soft);
    border: 1px solid var(--border);
    border-radius: 10px;
    font-size: 13px;
    margin: 4px 6px 4px 0;
    color: var(--text);
}}

.value-chip .doc-name {{
    color: var(--muted);
    font-weight: 600;
    margin-right: 6px;
    font-size: 11.5px;
}}

/* Sidebar nav items */
.nav-item {{
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 12px 14px;
    border-radius: 12px;
    margin-bottom: 6px;
    font-size: 14px;
    font-weight: 600;
    color: var(--text-dim);
    transition: all 0.2s ease;
    cursor: pointer;
}}

.nav-item:hover {{
    background: var(--accent-soft);
    color: var(--accent);
}}

.nav-item.active {{
    background: linear-gradient(135deg, rgba(251,146,60,0.15), rgba(249,115,22,0.08));
    color: var(--accent);
    border: 1px solid rgba(249,115,22,0.25);
}}

/* Footer */
.core-footer {{
    text-align: center;
    padding: 28px 20px;
    margin-top: 40px;
    border-top: 1px solid var(--border);
}}

.core-footer .brand {{
    font-weight: 800;
    color: var(--accent);
    font-size: 13px;
    letter-spacing: 0.5px;
}}

.core-footer .tagline {{
    color: var(--muted);
    font-size: 12px;
    margin-top: 4px;
}}

/* Hide Streamlit branding */
#MainMenu, footer, header {{
    visibility: hidden;
}}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 6. HEADER
# =====================================================

header_col1, header_col2 = st.columns([5, 1])

with header_col1:
    st.markdown(f"""
    <div class="core-hero">
        <div class="core-hero-left">
            {CORE_LOGO}
            <div>
                <div class="core-title">
                    C<span class="orange">O</span>RE
                </div>
                <div class="core-subtitle">
                    INTELLIGENT DOCUMENT AI
                </div>
            </div>
        </div>
        <div class="core-pill">
            <span class="dot"></span>
            SYSTEM ONLINE
        </div>
    </div>
    """, unsafe_allow_html=True)

with header_col2:
    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    if st.button(
        "☀️  Light" if dark else "🌙  Dark",
        use_container_width=True,
        key="theme_toggle"
    ):
        st.session_state.theme = "Light" if dark else "Dark"
        st.rerun()


# =====================================================
# 7. MODEL LOADING
# =====================================================

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


# =====================================================
# 8. DOCUMENT EXTRACTION
# =====================================================

def extract_text(uploaded_file):
    name = uploaded_file.name.lower()
    try:
        if name.endswith(".pdf"):
            pdf = fitz.open(stream=uploaded_file.getvalue(), filetype="pdf")
            text = "\n".join(page.get_text() for page in pdf)
            pdf.close()
            return text

        elif name.endswith(".docx"):
            if Document is None:
                return ""
            doc = Document(uploaded_file)
            return "\n".join(paragraph.text for paragraph in doc.paragraphs)

        elif name.endswith(".txt"):
            return uploaded_file.getvalue().decode("utf-8", errors="ignore")

    except Exception as e:
        st.error(f"Extraction error: {e}")

    return ""


# =====================================================
# 9. TEXT CHUNKING
# =====================================================

def split_text(text, chunk_size=800, overlap=150):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        chunk = words[start:start + chunk_size]
        chunks.append(" ".join(chunk))
        start += chunk_size - overlap
    return chunks


# =====================================================
# 10. SEMANTIC SEARCH
# =====================================================

def semantic_search(query, chunks, model):
    if not chunks:
        return []

    embeddings = model.encode(chunks, normalize_embeddings=True)
    query_embedding = model.encode([query], normalize_embeddings=True)[0]
    scores = np.dot(embeddings, query_embedding)
    indices = np.argsort(scores)[::-1][:4]

    return [chunks[i] for i in indices if scores[i] > 0.15]


# =====================================================
# 11. GROQ RESPONSE
# =====================================================

def ask_groq(prompt, system_prompt=None):
    client = get_client()
    if not client:
        return "GROQ_API_KEY is missing. Configure your API key."

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": system_prompt or
                    "You are CORE, an intelligent document assistant."
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.2
        )
        return response.choices[0].message.content

    except Exception as e:
        return f"AI Error: {str(e)}"


# =====================================================
# 12. SIDEBAR
# =====================================================

with st.sidebar:
    st.markdown(f"""
    <div style="padding: 8px 4px 20px 4px;">
        <div style="display:flex;align-items:center;gap:12px;">
            <div style="width:44px;height:44px;border-radius:14px;
                        background:linear-gradient(135deg,#FB923C,#EA580C);
                        display:flex;align-items:center;justify-content:center;
                        color:white;font-weight:900;font-size:18px;
                        box-shadow:0 6px 16px rgba(249,115,22,0.35);">
                C
            </div>
            <div>
                <div style="font-weight:800;font-size:17px;color:{text};">
                    CORE
                </div>
                <div style="font-size:11px;color:{muted};letter-spacing:1px;
                            font-weight:600;">
                    DOCUMENT AI
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div style="font-size:11px;font-weight:700;color:{muted};
                letter-spacing:1.5px;text-transform:uppercase;
                padding: 8px 4px;">
        Platform
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="nav-item active">
        <span>📄</span> CORE ASSISTANT
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="nav-item">
        <span>🔍</span> CORE VERIFY
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<hr style='margin: 24px 0;'>", unsafe_allow_html=True)

    st.markdown(f"""
    <div style="font-size:11px;font-weight:700;color:{muted};
                letter-spacing:1.5px;text-transform:uppercase;
                padding: 8px 4px;">
        System
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="nav-item">
        <span>⚙️</span> Settings
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="nav-item">
        <span>📊</span> Analytics
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='flex:1'></div>", unsafe_allow_html=True)

    st.markdown(f"""
    <div style="margin-top: 40px; padding: 14px;
                background: {card_soft}; border-radius: 14px;
                border: 1px solid {border};">
        <div style="font-size:11px;color:{muted};font-weight:600;
                    letter-spacing:1px;text-transform:uppercase;">
            Version
        </div>
        <div style="font-size:15px;font-weight:800;color:{text};
                    margin-top:4px;">
            CORE v3.0
        </div>
        <div style="font-size:11px;color:{muted};margin-top:6px;">
            Built for intelligent document analysis.
        </div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 13. MAIN TABS
# =====================================================

assistant_tab, verify_tab = st.tabs([
    "📄   CORE ASSISTANT",
    "🔍   CORE VERIFY"
])


# =====================================================
# 14. CORE ASSISTANT
# =====================================================

with assistant_tab:
    st.markdown(f"""
    <div class="section-title">CORE Assistant</div>
    <div class="section-desc">
        Upload your documents and ask questions using AI-powered semantic search.
    </div>
    """, unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key="assistant_upload",
        label_visibility="collapsed"
    )

    if uploaded_files:
        all_text = []
        for file in uploaded_files:
            extracted = extract_text(file)
            if extracted.strip():
                all_text.append(extracted)

        combined_text = "\n".join(all_text)
        file_hash = hashlib.sha256(combined_text.encode()).hexdigest()

        if combined_text and st.session_state.get("doc_hash") != file_hash:
            with st.spinner("Processing documents..."):
                chunks = split_text(combined_text)
                st.session_state.documents = chunks
                st.session_state.doc_hash = file_hash

            st.success(f"✅ {len(uploaded_files)} document(s) processed and indexed.")

    if st.session_state.documents:
        st.markdown("<hr>", unsafe_allow_html=True)

        # Custom chat message renderer
        for message in st.session_state.messages:
            if message["role"] == "user":
                st.markdown(f"""
                <div class="chat-row user">
                    <div class="chat-avatar user">👤</div>
                    <div class="chat-bubble user">{html.escape(message["content"])}</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                # Render assistant markdown safely
                st.markdown(f"""
                <div class="chat-row">
                    <div class="chat-avatar assistant">C</div>
                    <div class="chat-bubble assistant">{message["content"]}</div>
                </div>
                """, unsafe_allow_html=True)

        question = st.chat_input("Ask anything about your uploaded documents...")

        if question:
            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.spinner("CORE is thinking..."):
                model = load_embedding_model()
                relevant_chunks = semantic_search(
                    question,
                    st.session_state.documents,
                    model
                )
                context = "\n\n".join(relevant_chunks)

                prompt = f"""
                DOCUMENT CONTEXT:

                {context}

                USER QUESTION:

                {question}

                Answer using the document context.
                If the answer is unavailable, clearly say so.
                """

                answer = ask_groq(prompt)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            st.rerun()

    else:
        st.markdown(f"""
        <div class="empty-state">
            <div class="icon">📄</div>
            <div class="title">No documents yet</div>
            <div class="subtitle">
                Upload a PDF, DOCX, or TXT file to begin the conversation.
            </div>
        </div>
        """, unsafe_allow_html=True)


# =====================================================
# 15. CORE VERIFY - EXTRACTION
# =====================================================

def extract_document_details(text):
    prompt = f"""
    Extract important identity and document information.

    Return ONLY valid JSON.

    Extract fields such as:
    name, date_of_birth, document_number, address,
    phone_number, email, gender, issue_date, expiry_date

    Do not invent missing information.
    Use null for unavailable fields.

    DOCUMENT:

    {text[:12000]}

    JSON FORMAT:

    {{
        "name": null,
        "date_of_birth": null,
        "document_number": null,
        "address": null,
        "phone_number": null,
        "email": null,
        "gender": null,
        "issue_date": null,
        "expiry_date": null
    }}
    """

    response = ask_groq(prompt)

    try:
        cleaned = re.sub(r"```(?:json)?|```", "", response).strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1:
            return {}
        return json.loads(cleaned[start:end + 1])
    except Exception:
        return {}


# =====================================================
# 16. CORE VERIFY - COMPARISON
# =====================================================

def compare_documents(documents):
    fields = [
        "name", "date_of_birth", "document_number", "address",
        "phone_number", "email", "gender", "issue_date", "expiry_date"
    ]

    report = []

    for field in fields:
        values = []
        for document_name, details in documents:
            value = details.get(field)
            if value:
                values.append({
                    "document": document_name,
                    "value": str(value).strip()
                })

        if len(values) < 2:
            status = "No applicable"
            explanation = "Insufficient information for comparison."
        else:
            unique_values = set(
                re.sub(r"\s+", " ", item["value"].lower())
                for item in values
            )
            if len(unique_values) == 1:
                status = "Verified"
                explanation = "Available document values match."
            else:
                status = "Mismatch"
                explanation = "Different values detected. Human review required."

        report.append({
            "field": field.replace("_", " ").title(),
            "status": status,
            "values": values,
            "explanation": explanation
        })

    return report


# =====================================================
# 17. CORE VERIFY INTERFACE
# =====================================================

with verify_tab:
    st.markdown(f"""
    <div class="section-title">CORE Verify</div>
    <div class="section-desc">
        Compare information across multiple documents and detect inconsistencies.
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div style="background:{accent_soft};border:1px solid rgba(249,115,22,0.25);
                border-radius:14px;padding:14px 18px;margin-bottom:20px;
                display:flex;align-items:center;gap:12px;">
        <span style="font-size:20px;">💡</span>
        <span style="font-size:13.5px;color:{text_dim};">
            Upload up to 9 documents. CORE extracts available details
            and identifies matching or conflicting values.
        </span>
    </div>
    """, unsafe_allow_html=True)

    verify_files = st.file_uploader(
        "Upload documents for verification",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key="verify_upload",
        label_visibility="collapsed"
    )

    if verify_files:
        if len(verify_files) > 9:
            st.error("Maximum 9 documents allowed.")
        else:
            st.markdown(f"""
            <div style="background:{card};border:1px solid {border};
                        border-radius:14px;padding:16px 20px;margin-bottom:16px;">
                <div style="font-size:13px;color:{muted};font-weight:600;
                            text-transform:uppercase;letter-spacing:1px;
                            margin-bottom:10px;">
                    Selected Documents ({len(verify_files)})
                </div>
                <div>
                    {''.join(f'<span class="value-chip">📄 {html.escape(f.name)}</span>' for f in verify_files)}
                </div>
            </div>
            """, unsafe_allow_html=True)

            if st.button("🚀  START VERIFICATION", use_container_width=True):
                extracted_documents = []
                progress = st.progress(0)

                for index, file in enumerate(verify_files):
                    with st.spinner(f"Analyzing {file.name}..."):
                        document_text = extract_text(file)
                        if document_text.strip():
                            details = extract_document_details(document_text)
                            extracted_documents.append((file.name, details))

                    progress.progress((index + 1) / len(verify_files))

                if len(extracted_documents) < 2:
                    st.error(
                        "At least two readable documents are required for comparison."
                    )
                else:
                    report = compare_documents(extracted_documents)
                    st.session_state.verify_report = report
                    st.success("✅ Document comparison completed!")


# =====================================================
# 18. VERIFICATION REPORT
# =====================================================

    if st.session_state.verify_report:
        st.markdown("<hr>", unsafe_allow_html=True)

        st.markdown(f"""
        <div class="section-title">Verification Report</div>
        <div class="section-desc">
            Detailed comparison across all uploaded documents.
        </div>
        """, unsafe_allow_html=True)

        report = st.session_state.verify_report

        verified = sum(1 for item in report if item["status"] == "Verified")
        mismatches = sum(1 for item in report if item["status"] == "Mismatch")
        not_applicable = sum(1 for item in report if item["status"] == "No applicable")

        c1, c2, c3 = st.columns(3)
        c1.metric("✅ Verified", verified)
        c2.metric("⚠️ Mismatch", mismatches)
        c3.metric("— No Applicable", not_applicable)

        st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

        for item in report:
            status_class = (
                "verified" if item["status"] == "Verified"
                else "mismatch" if item["status"] == "Mismatch"
                else "na"
            )
            status_icon = (
                "✓" if item["status"] == "Verified"
                else "✕" if item["status"] == "Mismatch"
                else "—"
            )

            values_html = "".join(
                f'<span class="value-chip">'
                f'<span class="doc-name">📄 {html.escape(v["document"])}</span>'
                f'{html.escape(v["value"])}'
                f'</span>'
                for v in item["values"]
            ) or f'<span style="color:{muted};font-size:13px;">No values available</span>'

            st.markdown(f"""
            <div class="report-field">
                <div class="report-field-header">
                    <div class="report-field-name">{html.escape(item["field"])}</div>
                    <div class="status-badge {status_class}">
                        {status_icon} {item["status"]}
                    </div>
                </div>
                <div class="report-explanation">
                    {html.escape(item["explanation"])}
                </div>
                <div>{values_html}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)

        st.markdown(f"""
        <div style="background:rgba(245,158,11,0.10);border:1px solid rgba(245,158,11,0.3);
                    border-radius:16px;padding:20px 24px;">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:10px;">
                <span style="font-size:18px;">⚠️</span>
                <span style="font-weight:800;color:{warning};font-size:14px;
                            letter-spacing:0.5px;text-transform:uppercase;">
                    Human Review Required
                </span>
            </div>
            <div style="color:{text_dim};font-size:13.5px;line-height:1.6;">
                CORE identifies differences in extracted document information.
                A matching result does not establish document authenticity, identity,
                or legal validity. OCR errors and extraction mistakes are possible.
                All important decisions require human review.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

        report_json = json.dumps(report, indent=4)

        st.download_button(
            "⬇️  Download Verification Report",
            data=report_json,
            file_name="CORE_Verification_Report.json",
            mime="application/json",
            use_container_width=True
        )


# =====================================================
# 19. FOOTER
# =====================================================

st.markdown(f"""
<div class="core-footer">
    <div class="brand">CORE v3.0</div>
    <div class="tagline">Intelligent Document Analysis Platform</div>
    <div class="tagline" style="margin-top:6px;opacity:0.7;">
        Designed to make document intelligence simpler.
    </div>
</div>
""", unsafe_allow_html=True)
