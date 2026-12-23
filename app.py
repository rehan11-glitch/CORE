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
<svg width="65" height="65" viewBox="0 0 100 100"
xmlns="http://www.w3.org/2000/svg">

<rect width="100" height="100" rx="25"
fill="#F97316"/>

<path d="M68 29
C58 18 39 19 27 32
C12 49 20 76 41 82
C52 86 64 81 71 72"
stroke="white"
stroke-width="11"
fill="none"
stroke-linecap="round"/>

<circle cx="68" cy="50" r="7" fill="white"/>

</svg>
"""


# =====================================================
# 4. THEME
# =====================================================

dark = st.session_state.theme == "Dark"

if dark:

    bg = "#111315"
    card = "#1B1E21"
    text = "#F5F5F4"
    muted = "#A1A1AA"
    border = "#303438"

else:

    bg = "#F7F7F5"
    card = "#FFFFFF"
    text = "#202124"
    muted = "#71717A"
    border = "#E5E5E5"


st.markdown(f"""
<style>

.stApp {{
    background-color: {bg};
    color: {text};
}}

section[data-testid="stSidebar"] {{
    background-color: {card};
    border-right: 1px solid {border};
}}

h1, h2, h3, p, label {{
    color: {text};
}}

.core-card {{
    background: {card};
    border: 1px solid {border};
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 15px;
}}

.core-title {{
    font-size: 38px;
    font-weight: 800;
    letter-spacing: -1.5px;
}}

.core-orange {{
    color: #F97316;
}}

.core-muted {{
    color: {muted};
}}

.stButton > button {{
    background: #F97316;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    min-height: 42px;
}}

.stButton > button:hover {{
    background: #EA580C;
    color: white;
    border: none;
}}

[data-testid="stFileUploader"] {{
    border: 1px dashed #F97316;
    border-radius: 12px;
    padding: 12px;
}}

.stTabs [data-baseweb="tab-list"] {{
    gap: 20px;
}}

.stTabs [aria-selected="true"] {{
    color: #F97316 !important;
}}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 5. HEADER
# =====================================================

col1, col2 = st.columns([5, 1])

with col1:

    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:15px;">
        {CORE_LOGO}
        <div>
            <div class="core-title">
                C<span class="core-orange">O</span>RE
            </div>
            <div style="color:{muted};font-size:12px;
            letter-spacing:3px;">
                INTELLIGENT DOCUMENT AI
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:

    if st.button(
        "☀️ Light" if dark else "🌙 Dark",
        use_container_width=True
    ):

        st.session_state.theme = (
            "Light" if dark else "Dark"
        )

        st.rerun()


st.markdown("---")


# =====================================================
# 6. MODEL LOADING
# =====================================================

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer(
        "all-MiniLM-L6-v2"
    )


# =====================================================
# 7. DOCUMENT EXTRACTION
# =====================================================

def extract_text(uploaded_file):

    name = uploaded_file.name.lower()

    try:

        if name.endswith(".pdf"):

            pdf = fitz.open(
                stream=uploaded_file.getvalue(),
                filetype="pdf"
            )

            text = "\n".join(
                page.get_text()
                for page in pdf
            )

            pdf.close()

            return text

        elif name.endswith(".docx"):

            if Document is None:
                return ""

            doc = Document(uploaded_file)

            return "\n".join(
                paragraph.text
                for paragraph in doc.paragraphs
            )

        elif name.endswith(".txt"):

            return uploaded_file.getvalue().decode(
                "utf-8",
                errors="ignore"
            )

    except Exception as e:

        st.error(f"Extraction error: {e}")

    return ""


# =====================================================
# 8. TEXT CHUNKING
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
# 9. SEMANTIC SEARCH
# =====================================================

def semantic_search(query, chunks, model):

    if not chunks:
        return []

    embeddings = model.encode(
        chunks,
        normalize_embeddings=True
    )

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )[0]

    scores = np.dot(
        embeddings,
        query_embedding
    )

    indices = np.argsort(scores)[::-1][:4]

    return [
        chunks[i]
        for i in indices
        if scores[i] > 0.15
    ]


# =====================================================
# 10. GROQ RESPONSE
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

                {
                    "role": "user",
                    "content": prompt
                }

            ],

            temperature=0.2

        )

        return response.choices[0].message.content

    except Exception as e:

        return f"AI Error: {str(e)}"


# =====================================================
# 11. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("## 🟠 CORE")

    st.caption("Intelligent Document Platform")

    st.markdown("---")

    st.markdown("### Platform")

    st.markdown("📄 CORE ASSISTANT")

    st.markdown("🔍 CORE VERIFY")

    st.markdown("---")

    st.caption("CORE v2.1")

    st.caption("Built for intelligent document analysis.")


# =====================================================
# 12. MAIN TABS
# =====================================================

assistant_tab, verify_tab = st.tabs([

    "📄 CORE ASSISTANT",

    "🔍 CORE VERIFY"

])


# =====================================================
# 13. CORE ASSISTANT
# =====================================================

with assistant_tab:

    st.markdown("## CORE ASSISTANT")

    st.markdown(
        "Upload your documents and ask questions using AI."
    )

    uploaded_files = st.file_uploader(

        "Upload documents",

        type=["pdf", "docx", "txt"],

        accept_multiple_files=True,

        key="assistant_upload"

    )

    if uploaded_files:

        all_text = []

        for file in uploaded_files:

            extracted = extract_text(file)

            if extracted.strip():

                all_text.append(extracted)

        combined_text = "\n".join(all_text)

        file_hash = hashlib.sha256(
            combined_text.encode()
        ).hexdigest()

        if combined_text:

            if st.session_state.get("doc_hash") != file_hash:

                with st.spinner("Processing documents..."):

                    chunks = split_text(combined_text)

                    st.session_state.documents = chunks

                    st.session_state.doc_hash = file_hash

                st.success(
                    f"{len(uploaded_files)} document(s) processed."
                )

    if st.session_state.documents:

        st.markdown("---")

        st.markdown("### Ask CORE")

        question = st.chat_input(
            "Ask anything about your uploaded documents..."
        )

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

                context = "\n\n".join(
                    relevant_chunks
                )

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

        for message in st.session_state.messages:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])


# =====================================================
# 14. CORE VERIFY - EXTRACTION
# =====================================================

def extract_document_details(text):

    prompt = f"""
    Extract important identity and document information.

    Return ONLY valid JSON.

    Extract fields such as:

    name
    date_of_birth
    document_number
    address
    phone_number
    email
    gender
    issue_date
    expiry_date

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

        cleaned = re.sub(
            r"```(?:json)?|```",
            "",
            response
        ).strip()

        start = cleaned.find("{")
        end = cleaned.rfind("}")

        if start == -1 or end == -1:
            return {}

        return json.loads(
            cleaned[start:end + 1]
        )

    except Exception:

        return {}


# =====================================================
# 15. CORE VERIFY - COMPARISON
# =====================================================

def compare_documents(documents):

    fields = [

        "name",
        "date_of_birth",
        "document_number",
        "address",
        "phone_number",
        "email",
        "gender",
        "issue_date",
        "expiry_date"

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

            explanation = (
                "Insufficient information for comparison."
            )

        else:

            unique_values = set(

                re.sub(
                    r"\s+",
                    " ",
                    item["value"].lower()
                )

                for item in values

            )

            if len(unique_values) == 1:

                status = "Verified"

                explanation = (
                    "Available document values match."
                )

            else:

                status = "Mismatch"

                explanation = (
                    "Different values detected. "
                    "Human review required."
                )

        report.append({

            "field": field.replace("_", " ").title(),

            "status": status,

            "values": values,

            "explanation": explanation

        })

    return report


# =====================================================
# 16. CORE VERIFY INTERFACE
# =====================================================

with verify_tab:

    st.markdown("## CORE VERIFY")

    st.markdown(
        "Compare information across multiple documents."
    )

    st.info(
        "Upload up to 9 documents. CORE extracts available "
        "details and identifies matching or conflicting values."
    )

    verify_files = st.file_uploader(

        "Upload documents for verification",

        type=["pdf", "docx", "txt"],

        accept_multiple_files=True,

        key="verify_upload",

    )

    if verify_files:

        if len(verify_files) > 9:

            st.error(
                "Maximum 9 documents allowed."
            )

        else:

            st.markdown(
                f"**{len(verify_files)} document(s) selected.**"
            )

            for file in verify_files:

                st.write(
                    "📄 " + file.name
                )

            if st.button(
                "START VERIFICATION",
                use_container_width=True
            ):

                extracted_documents = []

                progress = st.progress(0)

                for index, file in enumerate(verify_files):

                    with st.spinner(
                        f"Analyzing {file.name}..."
                    ):

                        document_text = extract_text(file)

                        if document_text.strip():

                            details = extract_document_details(
                                document_text
                            )

                            extracted_documents.append((

                                file.name,

                                details

                            ))

                    progress.progress(
                        (index + 1) / len(verify_files)
                    )

                if len(extracted_documents) < 2:

                    st.error(
                        "At least two readable documents "
                        "are required for comparison."
                    )

                else:

                    report = compare_documents(
                        extracted_documents
                    )

                    st.session_state.verify_report = report

                    st.success(
                        "Document comparison completed!"
                    )


# =====================================================
# 17. VERIFICATION REPORT
# =====================================================

    if st.session_state.verify_report:

        st.markdown("---")

        st.markdown("### VERIFICATION REPORT")

        report = st.session_state.verify_report

        verified = sum(
            1 for item in report
            if item["status"] == "Verified"
        )

        mismatches = sum(
            1 for item in report
            if item["status"] == "Mismatch"
        )

        not_applicable = sum(
            1 for item in report
            if item["status"] == "No applicable"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("Verified", verified)

        c2.metric("Mismatch", mismatches)

        c3.metric("No applicable", not_applicable)

        st.markdown("---")

        for item in report:

            with st.container(border=True):

                col1, col2 = st.columns([3, 1])

                with col1:

                    st.markdown(
                        f"**{item['field']}**"
                    )

                    st.caption(
                        item["explanation"]
                    )

                    for value in item["values"]:

                        st.write(
                            f"📄 {value['document']}: "
                            f"{value['value']}"
                        )

                with col2:

                    if item["status"] == "Verified":

                        st.success("Verified")

                    elif item["status"] == "Mismatch":

                        st.error("Mismatch")

                    else:

                        st.warning("No applicable")

        st.markdown("---")

        st.warning(
            """
            HUMAN REVIEW REQUIRED

            CORE identifies differences in extracted document
            information. A matching result does not establish
            document authenticity, identity, or legal validity.
            OCR errors and extraction mistakes are possible.
            All important decisions require human review.
            """
        )

        report_json = json.dumps(
            report,
            indent=4
        )

        st.download_button(

            "⬇️ Download Verification Report",

            data=report_json,

            file_name="CORE_Verification_Report.json",

            mime="application/json",

            use_container_width=True

        )


# =====================================================
# 18. FOOTER
# =====================================================

st.markdown("---")

st.markdown(

    f"""
    <div style="text-align:center;color:{muted};
    padding:15px;font-size:12px;">

    <b style="color:#F97316;">CORE v2.1</b>

    <br>

    Intelligent Document Analysis Platform

    <br>

    Designed to make document intelligence simpler.

    </div>
    """,

    unsafe_allow_html=True

)
