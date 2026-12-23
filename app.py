
import streamlit as st
import fitz
import hashlib
import json
import os
import re
import html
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
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

DEFAULTS = {
    "theme": "Dark",
    "messages": [],
    "documents": {},
    "verify_report": None,
    "manual_api_key": "",
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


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
    }


st.markdown(
    f"""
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
        background: linear-gradient(
            135deg,
            var(--core-panel),
            var(--core-panel2)
        );
        border: 1px solid var(--core-line);
        border-radius: 24px;
        padding: 26px 28px;
        margin: 16px 0 22px 0;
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
    }}

    .metric-label {{
        font-size: 11px;
        color: var(--core-muted);
        text-transform: uppercase;
        letter-spacing: 1.2px;
        font-weight: 700;
    }}

    .metric-value {{
        font-family: 'Space Grotesk';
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
    }}

    .muted {{
        color: var(--core-muted) !important;
    }}

    .status-pill {{
        display: inline-block;
        padding: 5px 10px;
        border-radius: 99px;
        background: var(--core-soft);
        color: var(--core-accent);
        font-size: 11px;
        font-weight: 800;
        letter-spacing: .5px;
    }}

    div.stButton > button,
    div.stDownloadButton > button {{
        border-radius: 11px;
        border: 1px solid var(--core-line);
        font-weight: 700;
        min-height: 42px;
    }}

    div.stButton > button[kind="primary"] {{
        background: var(--core-accent);
        color: #fff;
        border: 0;
    }}

    div.stButton > button:hover,
    div.stDownloadButton > button:hover {{
        border-color: var(--core-accent);
        color: var(--core-accent);
    }}

    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea {{
        background: var(--core-input);
        color: var(--core-text);
        border: 1px solid var(--core-line);
        border-radius: 10px;
    }}

    [data-testid="stFileUploader"] section {{
        background: var(--core-panel2);
        border: 1px dashed var(--core-line);
        border-radius: 14px;
    }}

    [data-testid="stTabs"] button {{
        font-weight: 700;
    }}

    [data-testid="stAlert"] {{
        border-radius: 12px;
    }}

    .stChatMessage {{
        border: 1px solid var(--core-line);
        border-radius: 14px;
    }}

    hr {{
        border-color: var(--core-line);
    }}

    footer {{
        visibility: hidden;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# CORE LOGO
# =========================================================

def logo_svg():
    return """
    <svg width="34" height="34"
         viewBox="0 0 64 64"
         fill="none"
         xmlns="http://www.w3.org/2000/svg">

        <path
            d="M47.5 17.5C43.4 13.4 38.1 11
            31.8 11C19.9 11 11 20.1 11 32
            S19.9 53 31.8 53C38.1 53
            43.4 50.6 47.5 46.5"
            stroke="white"
            stroke-width="8"
            stroke-linecap="round"
        />

        <path
            d="M35 32H52"
            stroke="white"
            stroke-width="8"
            stroke-linecap="round"
        />

    </svg>
    """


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

    return Groq(
        api_key=key,
        timeout=60.0,
        max_retries=2,
    )


def ask_groq(
    prompt,
    system_prompt="You are CORE, a precise and helpful document AI assistant."
):

    client = get_groq_client()

    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        temperature=0.2,
        max_completion_tokens=3000,
    )

    answer = response.choices[0].message.content

    if not answer:
        raise RuntimeError(
            "The AI returned an empty response. Please try again."
        )

    return answer.strip()


def friendly_error(error):

    message = str(error)
    lower = message.lower()

    if "401" in lower or "invalid_api_key" in lower:
        return (
            "Groq rejected the API key. Check your "
            "GROQ_API_KEY secret."
        )

    if "403" in lower or "permission" in lower:
        return (
            "This API key does not have permission "
            "to use the selected Groq model."
        )

    if "404" in lower or "model_not_found" in lower:
        return (
            f"Groq could not find model {MODEL_ID} "
            "for this API key. Check the active model list "
            "in your Groq account."
        )

    if "429" in lower or "rate_limit" in lower:
        return (
            "Groq rate limit reached. Wait a little "
            "and try again."
        )

    if "timeout" in lower:
        return "The AI request timed out. Please try again."

    return f"CORE could not complete the request: {message}"


# =========================================================
# DOCUMENT EXTRACTION
# =========================================================

def extract_document(uploaded_file):

    name = uploaded_file.name
    data = uploaded_file.getvalue()
    suffix = name.lower().rsplit(".", 1)[-1]

    if suffix == "pdf":

        pdf = fitz.open(
            stream=data,
            filetype="pdf"
        )

        pages = [
            page.get_text("text")
            for page in pdf
        ]

        page_count = len(pdf)
        pdf.close()

        text = "\n".join(pages)

    elif suffix == "docx":

        if Document is None:
            raise RuntimeError(
                "python-docx is not installed."
            )

        doc = Document(uploaded_file)

        text = "\n".join(
            paragraph.text
            for paragraph in doc.paragraphs
        )

        page_count = None

    elif suffix == "txt":

        text = data.decode(
            "utf-8",
            errors="ignore"
        )

        page_count = None

    else:

        raise ValueError(
            "Unsupported file type. Upload PDF, DOCX or TXT."
        )

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    ).strip()

    if not text:
        raise ValueError(
            f"No selectable text was found in {name}. "
            "Scanned PDFs need OCR before analysis."
        )

    return {
        "name": name,
        "text": text,
        "hash": hashlib.sha256(data).hexdigest(),
        "pages": page_count,
        "characters": len(text),
    }


def chunk_text(
    text,
    chunk_size=1100,
    overlap=160
):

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

    return SentenceTransformer(
        EMBEDDING_MODEL
    )


def lexical_retrieve(
    query,
    chunks,
    top_k=4
):

    query_terms = set(
        re.findall(r"\w+", query.lower())
    )

    scored = []

    for chunk in chunks:

        terms = re.findall(
            r"\w+",
            chunk.lower()
        )

        score = sum(
            1 for term in terms
            if term in query_terms
        )

        scored.append((score, chunk))

    scored.sort(
        key=lambda item: item[0],
        reverse=True
    )

    results = [
        chunk
        for score, chunk in scored[:top_k]
        if score > 0
    ]

    return results or chunks[:top_k]


def retrieve_context(
    query,
    document_texts,
    top_k=4
):

    chunks = []

    for doc_name, text in document_texts.items():

        for part in chunk_text(text):

            chunks.append(
                f"[Source: {doc_name}]\n{part}"
            )

    if not chunks:
        return ""

    try:

        embedding_model = load_embedding_model()

        if embedding_model is None:

            return "\n\n---\n\n".join(
                lexical_retrieve(
                    query,
                    chunks,
                    top_k
                )
            )

        vectors = embedding_model.encode(
            chunks,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        query_vector = embedding_model.encode(
            [query],
            convert_to_numpy=True,
            show_progress_bar=False
        )[0]

        norms = (
            np.linalg.norm(vectors, axis=1)
            * np.linalg.norm(query_vector)
        )

        scores = np.divide(
            vectors @ query_vector,
            norms,
            out=np.zeros(
                len(chunks),
                dtype=float
            ),
            where=norms != 0,
        )

        indices = np.argsort(scores)[::-1][:top_k]

        return "\n\n---\n\n".join(
            chunks[int(i)]
            for i in indices
        )

    except Exception:

        return "\n\n---\n\n".join(
            lexical_retrieve(
                query,
                chunks,
                top_k
            )
        )


# =========================================================
# CORE VERIFY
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
]


def parse_json_response(text):

    cleaned = text.strip()

    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned
    )

    cleaned = re.sub(
        r"\s*```$",
        "",
        cleaned
    )

    try:
        return json.loads(cleaned)

    except json.JSONDecodeError:

        match = re.search(
            r"\{.*\}",
            cleaned,
            flags=re.DOTALL
        )

        if not match:
            raise ValueError(
                "The AI did not return valid JSON. "
                "Please run verification again."
            )

        return json.loads(match.group(0))


def extract_document_fields(doc):

    schema = {
        field: ""
        for field in VERIFY_FIELDS
    }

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
        "You are a careful document data extraction system. Return valid JSON only."
    )

    data = parse_json_response(response)

    return {
        field: str(
            data.get(field, "") or ""
        ).strip()
        for field in VERIFY_FIELDS
    }


def normalize_value(value):

    value = str(value or "").strip().lower()

    value = re.sub(
        r"\s+",
        " ",
        value
    )

    value = re.sub(
        r"[^\w@.+\-/ ]",
        "",
        value
    )

    return value


def compare_documents(extracted):

    if len(extracted) < 2:
        raise ValueError(
            "Upload at least two documents to compare."
        )

    rows = []

    for field in VERIFY_FIELDS:

        values = [
            (doc_name, details.get(field, "").strip())
            for doc_name, details in extracted.items()
        ]

        present = [
            (name, value)
            for name, value in values
            if value
        ]

        if not present:

            status = "No applicable"

        elif len(present) != len(values):

            status = "No applicable"

        else:

            normalized = {
                normalize_value(value)
                for _, value in present
            }

            status = (
                "Verified"
                if len(normalized) == 1
                else "Mismatch"
            )

        rows.append({
            "Field": field.replace("_", " ").title(),
            "Status": status,
            "Values": values,
        })

    return rows


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown(
        f"""
        <div class="core-brand">
            <div class="core-mark">
                {logo_svg()}
            </div>

            <div>
                <div class="core-wordmark">CORE</div>
                <div class="core-subtitle">
                    INTELLIGENT DOCUMENT AI
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown(
        '<div class="eyebrow">Workspace</div>',
        unsafe_allow_html=True
    )

    selected_theme = st.radio(
        "Appearance",
        ["Dark", "Light"],
        index=(
            0 if st.session_state.theme == "Dark"
            else 1
        ),
        horizontal=True,
        label_visibility="collapsed",
    )

    if selected_theme != st.session_state.theme:

        st.session_state.theme = selected_theme
        st.rerun()

    st.markdown("---")

    st.markdown(
        '<div class="eyebrow">AI connection</div>',
        unsafe_allow_html=True
    )

    if not get_api_key():

        st.text_input(
            "Groq API key",
            type="password",
            key="manual_api_key",
            placeholder="gsk_...",
            help=(
                "Alternatively add GROQ_API_KEY "
                "in Streamlit Secrets."
            ),
        )

    else:

        st.success("Groq API key detected")

        st.caption(
            "Key loaded from Streamlit Secrets or environment."
        )

    st.caption(f"Model: `{MODEL_ID}`")

    st.markdown("---")

    st.markdown(
        '<div class="eyebrow">Documents</div>',
        unsafe_allow_html=True
    )

    assistant_files = st.file_uploader(
        "Upload files for CORE Assistant",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key="assistant_uploads",
    )

    if st.button(
        "Process assistant documents",
        use_container_width=True,
        type="primary"
    ):

        if not assistant_files:

            st.warning(
                "Choose at least one document first."
            )

        else:

            new_docs = {}

            with st.spinner(
                "Reading your documents..."
            ):

                for file in assistant_files:

                    try:

                        doc = extract_document(file)

                        new_docs[doc["name"]] = doc["text"]

                    except Exception as exc:

                        st.error(
                            f"{file.name}: {exc}"
                        )

            if new_docs:

                st.session_state.documents = new_docs
                st.session_state.messages = []

                st.success(
                    f"{len(new_docs)} document(s) ready."
                )

    if st.session_state.documents:

        st.caption(
            f"{len(st.session_state.documents)} document(s) in assistant workspace"
        )

        for doc_name in st.session_state.documents:

            st.caption("• " + doc_name)

    st.markdown("---")

    st.caption(
        "CORE v3.1  •  Built for clearer document workflows"
    )


# =========================================================
# MAIN HEADER
# =========================================================

st.markdown(
    f"""
    <div class="core-brand">
        <div class="core-mark">
            {logo_svg()}
        </div>

        <div>
            <div class="core-wordmark">CORE</div>
            <div class="core-subtitle">
                Understand documents. Find answers.
                Verify details.
            </div>
        </div>
    </div>

    <div class="hero">
        <div class="eyebrow">
            DOCUMENT INTELLIGENCE PLATFORM
        </div>

        <h1>Clarity at the core.</h1>

        <p>
            One workspace for document conversations,
            information extraction and cross-document checks.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# DASHBOARD METRICS
# =========================================================

m1, m2, m3 = st.columns(3)

with m1:

    st.markdown(
        f"""
        <div class="metric">
            <div class="metric-label">
                Assistant documents
            </div>

            <div class="metric-value">
                {len(st.session_state.documents)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with m2:

    st.markdown(
        """
        <div class="metric">
            <div class="metric-label">
                AI engine
            </div>

            <div class="metric-value"
                 style="font-size:19px">
                Groq · GPT-OSS
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with m3:

    verify_status = (
        "Ready"
        if st.session_state.verify_report
        else "Awaiting files"
    )

    st.markdown(
        f"""
        <div class="metric">
            <div class="metric-label">
                CORE Verify
            </div>

            <div class="metric-value"
                 style="font-size:19px">
                {verify_status}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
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

    st.markdown(
        """
        <p class="muted">
            Ask questions across the documents you processed
            in the sidebar. CORE retrieves relevant passages
            before generating an answer.
        </p>
        """,
        unsafe_allow_html=True,
    )

    if not st.session_state.documents:

        st.markdown(
            """
            <div class="panel">

                <span class="status-pill">
                    WAITING FOR DOCUMENTS
                </span>

                <h3 style="margin-top:12px">
                    Your workspace is ready.
                </h3>

                <p class="muted">
                    Upload one or more PDF, DOCX or TXT files
                    in the sidebar, then select
                    <b>Process assistant documents</b>.
                </p>

            </div>
            """,
            unsafe_allow_html=True,
        )

    else:

        col_a, col_b = st.columns([3, 1])

        with col_a:

            st.caption(
                "Documents currently available to CORE"
            )

        with col_b:

            if st.button(
                "Clear conversation",
                use_container_width=True
            ):

                st.session_state.messages = []
                st.rerun()

        for message in st.session_state.messages:

            with st.chat_message(message["role"]):

                st.markdown(
                    message["content"]
                )

        question = st.chat_input(
            "Ask anything about your documents..."
        )

        if question:

            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": question,
                }
            )

            with st.chat_message("user"):

                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner(
                    "CORE is reading the relevant passages..."
                ):

                    try:

                        context = retrieve_context(
                            question,
                            st.session_state.documents,
                            top_k=5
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
                            {
                                "role": "assistant",
                                "content": answer,
                            }
                        )

                    except Exception as exc:

                        st.error(
                            friendly_error(exc)
                        )


# =========================================================
# CORE VERIFY
# =========================================================

with verify_tab:

    st.markdown(
        "### Cross-document verification"
    )

    st.markdown(
        """
        <p class="muted">
            Extract selected fields from multiple documents
            and compare the values side by side.
            CORE flags differences for human review.
        </p>
        """,
        unsafe_allow_html=True,
    )

    verify_files = st.file_uploader(
        "Upload two or more documents to compare",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key="verify_uploads",
    )

    verify_col1, verify_col2 = st.columns([1, 2])

    with verify_col1:

        run_verify = st.button(
            "Run CORE VERIFY",
            type="primary",
            use_container_width=True,
            disabled=(
                not verify_files
                or len(verify_files) < 2
            ),
        )

    with verify_col2:

        st.caption(
            "Supported: PDF, DOCX and TXT. "
            "Use clear, readable documents."
        )

    if verify_files and len(verify_files) < 2:

        st.info(
            "Upload at least two documents to compare."
        )

    if run_verify:

        try:

            file_docs = []

            with st.spinner(
                "Extracting text from documents..."
            ):

                for file in verify_files:

                    file_docs.append(
                        extract_document(file)
                    )

            extracted = {}

            progress = st.progress(
                0,
                text="Starting field extraction..."
            )

            for index, doc in enumerate(file_docs):

                progress.progress(
                    (index + 1) / len(file_docs),
                    text=f"Analysing {doc['name']}...",
                )

                extracted[doc["name"]] = (
                    extract_document_fields(doc)
                )

            progress.empty()

            comparison = compare_documents(
                extracted
            )

            report = {
                "documents": list(extracted.keys()),
                "extracted_fields": extracted,
                "comparison": comparison,
                "disclaimer": (
                    "CORE identifies text-level consistency "
                    "differences only. It does not authenticate "
                    "documents or establish identity. "
                    "A qualified person must review the originals."
                ),
            }

            st.session_state.verify_report = report

            st.success(
                "Verification analysis completed."
            )

        except Exception as exc:

            st.error(
                friendly_error(exc)
            )

    report = st.session_state.verify_report

    if report:

        st.markdown("---")

        st.markdown(
            "#### Verification summary"
        )

        verified = sum(
            1 for row in report["comparison"]
            if row["Status"] == "Verified"
        )

        mismatch = sum(
            1 for row in report["comparison"]
            if row["Status"] == "Mismatch"
        )

        not_applicable = sum(
            1 for row in report["comparison"]
            if row["Status"] == "No applicable"
        )

        a, b, c = st.columns(3)

        with a:

            st.markdown(
                f"""
                <div class="metric">
                    <div class="metric-label">
                        Verified
                    </div>

                    <div class="metric-value"
                         style="color:{C['success']}">
                        {verified}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with b:

            st.markdown(
                f"""
                <div class="metric">
                    <div class="metric-label">
                        Mismatch
                    </div>

                    <div class="metric-value"
                         style="color:{C['danger']}">
                        {mismatch}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with c:

            st.markdown(
                f"""
                <div class="metric">
                    <div class="metric-label">
                        No applicable
                    </div>

                    <div class="metric-value">
                        {not_applicable}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        for row in report["comparison"]:

            status = row["Status"]

            if status == "Verified":

                color = C["success"]

            elif status == "Mismatch":

                color = C["danger"]

            else:

                color = C["muted"]

            with st.expander(
                f"{row['Field']}  ·  {status}",
                expanded=(status == "Mismatch")
            ):

                st.markdown(
                    f"""
                    <span style="color:{color};
                                 font-weight:800">
                        {html.escape(status.upper())}
                    </span>
                    """,
                    unsafe_allow_html=True,
                )

                for doc_name, value in row["Values"]:

                    st.write(
                        f"**{doc_name}:** "
                        f"{value if value else 'Not found'}"
                    )

        st.warning(
            report["disclaimer"]
        )

        report_json = json.dumps(
            report,
            indent=2,
            ensure_ascii=False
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

    st.markdown(
        "### Built around your documents."
    )

    left, right = st.columns(2)

    with left:

        st.markdown(
            """
            <div class="panel">

                <div class="eyebrow">
                    01 / ASSISTANT
                </div>

                <h3>CORE Assistant</h3>

                <p class="muted">
                    Retrieval-augmented question answering.
                    CORE searches relevant document passages
                    and uses AI to form an answer grounded
                    in those passages.
                </p>

            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:

        st.markdown(
            """
            <div class="panel">

                <div class="eyebrow">
                    02 / VERIFICATION
                </div>

                <h3>CORE Verify</h3>

                <p class="muted">
                    Extracts selected fields from multiple
                    files, compares the extracted values
                    and highlights possible inconsistencies
                    for review.
                </p>

            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info(
        "Important: CORE is an assistance tool. "
        "Text extraction and matching can make mistakes. "
        "It does not determine whether a document is genuine. "
        "Results should always be reviewed by a person "
        "against the original documents."
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    f"""
    <p style="
        text-align:center;
        color:{C['muted']};
        font-size:12px
    ">
        CORE  •  Intelligent Document AI  •
        Powered by Streamlit, Groq and semantic retrieval
    </p>
    """,
    unsafe_allow_html=True,
)
