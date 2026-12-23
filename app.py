
import streamlit as st
import fitz
import chromadb
import hashlib
import json
import re
import html
from sentence_transformers import SentenceTransformer
from groq import Groq

try:
    from docx import Document
except ImportError:
    Document = None


# =====================================================
# 1. CORE CONFIGURATION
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

if "doc_hash" not in st.session_state:
    st.session_state.doc_hash = None

if "collection" not in st.session_state:
    st.session_state.collection = None

if "document_name" not in st.session_state:
    st.session_state.document_name = None


# =====================================================
# 2. THEME ENGINE
# =====================================================

DARK = st.session_state.theme == "Dark"

BG = "#101114" if DARK else "#F7F7F8"
SIDEBAR = "#18191D" if DARK else "#FFFFFF"
CARD = "#1C1E23" if DARK else "#FFFFFF"
TEXT = "#F4F4F5" if DARK else "#202124"
MUTED = "#A1A1AA" if DARK else "#71717A"
BORDER = "#30323A" if DARK else "#E5E7EB"
INPUT = "#24262D" if DARK else "#FFFFFF"

st.markdown(f"""
<style>
.stApp {{
    background: {BG};
    color: {TEXT};
}}

[data-testid="stSidebar"] {{
    background: {SIDEBAR};
    border-right: 1px solid {BORDER};
}}

[data-testid="stSidebar"] * {{
    color: {TEXT};
}}

.block-container {{
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}}

h1, h2, h3, p, label {{
    color: {TEXT};
}}

.core-logo {{
    font-size: 42px;
    font-weight: 900;
    letter-spacing: -2px;
    color: #F07836;
    margin-bottom: 0;
}}

.core-subtitle {{
    font-size: 10px;
    letter-spacing: 3px;
    color: {MUTED};
    font-weight: 700;
}}

.core-card {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 15px;
}}

.core-badge {{
    display: inline-block;
    background: rgba(240,120,54,0.13);
    color: #F07836;
    padding: 6px 12px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1px;
}}

.core-muted {{
    color: {MUTED};
    font-size: 13px;
}}

.stButton > button {{
    background: #F07836;
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 42px;
}}

.stButton > button:hover {{
    background: #D96325;
    color: white;
    border: none;
}}

.stTextInput input,
.stTextArea textarea {{
    background: {INPUT};
    color: {TEXT};
    border-radius: 10px;
    border: 1px solid {BORDER};
}}

[data-testid="stFileUploader"] {{
    background: {CARD};
    border: 1px dashed #F07836;
    border-radius: 14px;
    padding: 12px;
}}

[data-testid="stChatMessage"] {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 14px;
}}

.stTabs [data-baseweb="tab"] {{
    color: {TEXT};
    font-weight: 700;
}}

.stTabs [aria-selected="true"] {{
    color: #F07836 !important;
}}

hr {{
    border-color: {BORDER};
}}

footer {{
    visibility: hidden;
}}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOGO
# =====================================================

CORE_LOGO = """
<div style="display:flex;align-items:center;gap:10px;">
<svg width="43" height="43" viewBox="0 0 100 100"
xmlns="http://www.w3.org/2000/svg">
<rect width="100" height="100" rx="25" fill="#F07836"/>
<path d="M68 31 C58 20 38 22 29 36
C18 54 28 76 48 78 C57 79 65 75 70 68"
fill="none" stroke="white" stroke-width="11"
stroke-linecap="round"/>
<circle cx="72" cy="70" r="7" fill="white"/>
</svg>
<div>
<div class="core-logo">CORE<span style="color:#F07836">.</span></div>
<div class="core-subtitle">INTELLIGENT DOCUMENT AI</div>
</div>
</div>
"""

# =====================================================
# 4. API AND MODEL CONFIGURATION
# =====================================================

try:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
except Exception:
    GROQ_API_KEY = ""

MODEL_NAME = "openai/gpt-oss-120b"


def get_groq_client():
    if not GROQ_API_KEY:
        return None
    return Groq(api_key=GROQ_API_KEY)


@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def get_chroma_client():
    return chromadb.Client()


# =====================================================
# 5. DOCUMENT TEXT EXTRACTION
# =====================================================

def extract_pdf_text(file_bytes):
    pdf = fitz.open(stream=file_bytes, filetype="pdf")
    pages = []

    for page_number, page in enumerate(pdf, start=1):
        text = page.get_text("text")
        if text.strip():
            pages.append(
                f"[Page {page_number}]\n{text}"
            )

    return "\n\n".join(pages)


def extract_docx_text(file_bytes):
    if Document is None:
        raise ValueError(
            "DOCX support requires python-docx. "
            "Add python-docx to requirements.txt."
        )

    import io
    doc = Document(io.BytesIO(file_bytes))

    paragraphs = [
        paragraph.text
        for paragraph in doc.paragraphs
        if paragraph.text.strip()
    ]

    return "\n".join(paragraphs)


def extract_document_text(uploaded_file):
    file_bytes = uploaded_file.getvalue()
    extension = uploaded_file.name.lower().split(".")[-1]

    if extension == "pdf":
        return extract_pdf_text(file_bytes)

    elif extension == "docx":
        return extract_docx_text(file_bytes)

    elif extension == "txt":
        return file_bytes.decode("utf-8", errors="ignore")

    raise ValueError("Unsupported document format.")


# =====================================================
# 6. CORE ASSISTANT - RAG PROCESSING
# =====================================================

def create_chunks(text, chunk_size=1000, overlap=150):
    chunks = []

    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def process_pdf(file_bytes, file_hash):
    pdf = fitz.open(stream=file_bytes, filetype="pdf")

    full_text = []

    for page_number, page in enumerate(pdf, start=1):
        page_text = page.get_text("text")

        if page_text.strip():
            full_text.append(
                f"[Page {page_number}]\n{page_text}"
            )

    combined_text = "\n\n".join(full_text)

    if not combined_text.strip():
        raise ValueError(
            "No readable text found. "
            "This PDF may be scanned."
        )

    chunks = create_chunks(combined_text)

    model = load_embedding_model()
    embeddings = model.encode(chunks).tolist()

    client = get_chroma_client()

    collection_name = "core_" + file_hash[:16]

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name
    )

    collection.add(
        ids=[
            f"chunk_{i}"
            for i in range(len(chunks))
        ],
        documents=chunks,
        embeddings=embeddings,
        metadatas=[
            {"chunk": i}
            for i in range(len(chunks))
        ]
    )

    return collection, len(pdf), len(chunks)


def ask_core_assistant(question):
    client = get_groq_client()

    if client is None:
        return (
            "Groq API key is missing. "
            "Please configure GROQ_API_KEY in Streamlit secrets."
        ), []

    collection = st.session_state.collection

    model = load_embedding_model()
    question_embedding = model.encode(
        [question]
    ).tolist()

    results = collection.query(
        query_embeddings=question_embedding,
        n_results=3
    )

    documents = results.get("documents", [[]])[0]
    context = "\n\n".join(documents)

    prompt = f"""
You are CORE, an intelligent document assistant.

Answer the user's question using the provided document context.

Rules:
- Be clear and accurate.
- Do not invent information.
- If the answer is not in the document, say so.
- Use simple language.
- Mention relevant page numbers when available.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2
    )

    answer = response.choices[0].message.content

    pages = sorted(set(
        re.findall(r"\[Page (\d+)\]", context)
    ))

    return answer, pages


# =====================================================
# 7. CORE VERIFY - AI FIELD EXTRACTION
# =====================================================

VERIFY_FIELDS = [
    "full_name",
    "date_of_birth",
    "registration_number",
    "father_name",
    "mother_name",
    "email",
    "phone_number",
    "address"
]


def extract_fields_with_ai(document_text, filename):
    client = get_groq_client()

    if client is None:
        raise ValueError(
            "Groq API key is required for CORE VERIFY."
        )

    prompt = f"""
You are a document information extraction assistant.

Extract the following fields from the supplied document:

- full_name
- date_of_birth
- registration_number
- father_name
- mother_name
- email
- phone_number
- address

Return ONLY a valid JSON object.
Use null when a field is not present.
Do not guess or invent information.
Preserve the original spelling and values.

DOCUMENT NAME:
{filename}

DOCUMENT TEXT:
{document_text[:12000]}
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    raw = response.choices[0].message.content.strip()

    raw = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        raw
    )

    data = json.loads(raw)

    return {
        field: (
            str(data.get(field)).strip()
            if data.get(field) not in [None, "", "null"]
            else None
        )
        for field in VERIFY_FIELDS
    }


def normalize_value(value):
    if value is None:
        return None

    value = str(value).strip().lower()
    value = re.sub(r"\s+", " ", value)

    return value if value else None


def compare_documents(extracted_documents):
    report = []

    for field in VERIFY_FIELDS:
        available = []

        for filename, values in extracted_documents.items():
            value = values.get(field)

            if value:
                available.append({
                    "document": filename,
                    "value": value
                })

        if len(available) < 2:
            status = "No applicable"

        else:
            normalized_values = {
                normalize_value(item["value"])
                for item in available
            }

            if len(normalized_values) == 1:
                status = "Verified"
            else:
                status = "Mismatch"

        report.append({
            "Field": field.replace("_", " ").title(),
            "Status": status,
            "Documents with data": len(available),
            "Extracted values": " | ".join(
                f'{item["document"]}: {item["value"]}'
                for item in available
            ) if available else "No information found"
        })

    return report


# =====================================================
# 8. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown(CORE_LOGO, unsafe_allow_html=True)

    st.write("")

    st.caption("YOUR DOCUMENT INTELLIGENCE WORKSPACE")

    st.divider()

    st.markdown("### Appearance")

    selected_theme = st.radio(
        "Choose interface",
        ["Dark", "Light"],
        index=0 if DARK else 1,
        horizontal=True
    )

    if selected_theme != st.session_state.theme:
        st.session_state.theme = selected_theme
        st.rerun()

    st.divider()

    st.markdown("### Workspace")

    st.markdown(
        """
        <div class="core-card">
        <b style="color:#F07836">01 · CORE ASSISTANT</b>
        <p class="core-muted">
        Ask questions and explore your PDF documents.
        </p>
        <br>
        <b style="color:#F07836">02 · CORE VERIFY</b>
        <p class="core-muted">
        Compare information across admission documents.
        </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.caption("CORE v2.1 · BUILT FOR INTELLIGENCE")


# =====================================================
# 9. MAIN HEADER
# =====================================================

st.markdown(CORE_LOGO, unsafe_allow_html=True)

st.write("")

st.markdown(
    '<span class="core-badge">INTELLIGENT DOCUMENT WORKSPACE</span>',
    unsafe_allow_html=True
)

st.write("")

st.title("Your documents. Smarter.")

st.markdown(
    f'<p style="color:{MUTED}">'
    'One workspace for document understanding and verification.'
    '</p>',
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# 10. MODULE NAVIGATION
# =====================================================

assistant_tab, verify_tab = st.tabs([
    "🧠  CORE ASSISTANT",
    "🛡️  CORE VERIFY"
])


# =====================================================
# 11. CORE ASSISTANT MODULE
# =====================================================

with assistant_tab:

    st.subheader("CORE Assistant")

    st.markdown(
        '<p class="core-muted">'
        'Upload a PDF, ask questions and get answers based on its contents.'
        '</p>',
        unsafe_allow_html=True
    )

    uploaded_pdf = st.file_uploader(
        "Upload your PDF document",
        type=["pdf"],
        key="assistant_pdf"
    )

    if uploaded_pdf is not None:

        file_bytes = uploaded_pdf.getvalue()

        file_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        if file_hash != st.session_state.doc_hash:

            with st.spinner(
                "CORE is reading and indexing your document..."
            ):

                try:
                    collection, pages, chunks = process_pdf(
                        file_bytes,
                        file_hash
                    )

                    st.session_state.collection = collection
                    st.session_state.doc_hash = file_hash
                    st.session_state.document_name = uploaded_pdf.name
                    st.session_state.messages = []
                    st.session_state.total_pages = pages
                    st.session_state.total_chunks = chunks

                except Exception as error:
                    st.error(f"Document processing failed: {error}")

        if st.session_state.doc_hash == file_hash:

            st.markdown(
                f"""
                <div class="core-card">
                <span class="core-badge">DOCUMENT READY</span>
                <h3>{html.escape(uploaded_pdf.name)}</h3>
                <p class="core-muted">
                {st.session_state.total_pages} pages
                · {st.session_state.total_chunks} text chunks
                </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            if not GROQ_API_KEY:
                st.warning(
                    "Add your Groq API key to enable AI answers."
                )

            for message in st.session_state.messages:

                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

            question = st.chat_input(
                "Ask anything about your document..."
            )

            if question:

                st.session_state.messages.append({
                    "role": "user",
                    "content": question
                })

                with st.chat_message("user"):
                    st.markdown(question)

                with st.chat_message("assistant"):

                    with st.spinner("CORE is thinking..."):

                        try:
                            answer, pages = ask_core_assistant(
                                question
                            )

                            if pages:
                                answer += (
                                    "\n\n**Relevant pages:** "
                                    + ", ".join(pages)
                                )

                            st.markdown(answer)

                        except Exception as error:
                            answer = (
                                f"Something went wrong: {error}"
                            )
                            st.error(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

    else:

        st.markdown(
            """
            <div class="core-card">
            <h3>Welcome to CORE Assistant.</h3>
            <p class="core-muted">
            Your AI-powered document companion is ready.
            Upload a PDF to begin exploring its contents.
            </p>
            </div>
            """,
            unsafe_allow_html=True
        )


# =====================================================
# 12. CORE VERIFY MODULE
# =====================================================

with verify_tab:

    st.subheader("CORE Verify")

    st.markdown(
        '<p class="core-muted">'
        'Compare information across multiple college admission documents.'
        '</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="core-card">
        <span class="core-badge">DOCUMENT VERIFICATION</span>
        <h3>One student. Multiple documents.</h3>
        <p class="core-muted">
        CORE extracts available details and checks whether
        corresponding information is consistent across documents.
        </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    uploaded_documents = st.file_uploader(
        "Upload up to 9 documents",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key="verify_documents"
    )

    if uploaded_documents:

        if len(uploaded_documents) > 9:
            st.error("Please upload a maximum of 9 documents.")

        else:

            st.write(
                f"**{len(uploaded_documents)} document(s) selected.**"
            )

            for document in uploaded_documents:
                st.write(f"📄 {document.name}")

            if st.button(
                "Start Verification",
                use_container_width=True
            ):

                if not GROQ_API_KEY:
                    st.error(
                        "Groq API key is missing. "
                        "Configure GROQ_API_KEY in Streamlit secrets."
                    )

                else:

                    extracted_documents = {}

                    progress = st.progress(0)

                    try:

                        for index, document in enumerate(
                            uploaded_documents
                        ):

                            with st.spinner(
                                f"Analyzing {document.name}..."
                            ):

                                document_text = extract_document_text(
                                    document
                                )

                                if not document_text.strip():
                                    raise ValueError(
                                        f"No readable text found in "
                                        f"{document.name}. "
                                        "Scanned PDFs need OCR support."
                                    )

                                extracted_documents[
                                    document.name
                                ] = extract_fields_with_ai(
                                    document_text,
                                    document.name
                                )

                            progress.progress(
                                (index + 1) / len(uploaded_documents)
                            )

                        report = compare_documents(
                            extracted_documents
                        )

                        st.session_state.verify_report = report
                        st.session_state.verify_data = extracted_documents

                        st.success(
                            "Document comparison completed!"
                        )

                    except Exception as error:
                        st.error(
                            f"Verification could not be completed: {error}"
                        )

    if "verify_report" in st.session_state:

        st.divider()

        st.markdown("### Verification Results")

        report = st.session_state.verify_report

        verified = sum(
            1 for item in report
            if item["Status"] == "Verified"
        )

        mismatches = sum(
            1 for item in report
            if item["Status"] == "Mismatch"
        )

        not_applicable = sum(
            1 for item in report
            if item["Status"] == "No applicable"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Verified", verified)
        col2.metric("Mismatch", mismatches)
        col3.metric("No applicable", not_applicable)

        st.dataframe(
            report,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### Extracted Document Details")

        for filename, values in st.session_state.verify_data.items():

            with st.expander(filename):

                for field, value in values.items():

                    st.write(
                        f"**{field.replace('_', ' ').title()}:** "
                        f"{value if value else 'Not found'}"
                    )

        report_json = json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        )

        st.download_button(
            "Download Verification Report",
            data=report_json,
            file_name="CORE_Verification_Report.json",
            mime="application/json",
            use_container_width=True
        )

        st.warning(
            "Important: A mismatch is an inconsistency requiring "
            "human review. It does not automatically mean a document "
            "is fraudulent. AI extraction can also make mistakes."
        )

    else:

        st.info(
            "Upload your documents above and select Start Verification "
            "to generate a comparison report."
        )


# =====================================================
# 13. FOOTER
# =====================================================

st.divider()

footer_col1, footer_col2 = st.columns(2)

with footer_col1:
    st.markdown(
        "**CORE.** · Intelligent Document AI"
    )

with footer_col2:
    st.markdown(
        "<p style='text-align:right;color:#F07836'>"
        "CORE v2.1 · Built with intelligence."
        "</p>",
        unsafe_allow_html=True
    )
