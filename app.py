
import streamlit as st
import fitz
import chromadb
import hashlib
from sentence_transformers import SentenceTransformer
from groq import Groq


# ==========================================
# CORE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CORE | AI Document Assistant",
    page_icon="🟠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# PREMIUM ORANGE + WHITE DESIGN
# ==========================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background: #FFFFFF;
    color: #252525;
}

/* Hide default Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #FFF8F3;
    border-right: 1px solid #F2E5DC;
}

/* Main content spacing */
.block-container {
    padding-top: 3rem;
    padding-bottom: 3rem;
    max-width: 1150px;
}

/* Typography */
h1, h2, h3 {
    color: #252525 !important;
    font-weight: 750 !important;
}

/* Orange primary buttons */
.stButton > button {
    background: #ED793B;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.2rem;
    font-weight: 600;
    transition: 0.2s ease;
}

.stButton > button:hover {
    background: #D96127;
    color: white;
    border: none;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #FFF8F3;
    border: 1px dashed #ED793B;
    border-radius: 14px;
    padding: 12px;
}

/* Chat input */
[data-testid="stChatInput"] {
    border: 1px solid #F0D9C9;
    border-radius: 14px;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: #FFF9F5;
    border: 1px solid #F4E9E1;
    border-radius: 14px;
    padding: 15px;
    margin-bottom: 12px;
}

/* Custom cards */
.core-card {
    background: #FFF8F3;
    border: 1px solid #F4E5DA;
    border-radius: 18px;
    padding: 25px;
    margin: 15px 0;
}

.core-badge {
    display: inline-block;
    background: #FFF0E5;
    color: #D96127;
    border-radius: 30px;
    padding: 6px 13px;
    font-size: 12px;
    font-weight: 700;
}

.core-muted {
    color: #888888;
    font-size: 14px;
}

.core-logo {
    color: #ED793B;
    font-size: 34px;
    font-weight: 850;
    letter-spacing: -1.5px;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SECURE GROQ CONFIGURATION
# ==========================================

try:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
except Exception:
    GROQ_API_KEY = ""


# ==========================================
# LOAD EMBEDDING MODEL
# ==========================================

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


# ==========================================
# INITIALIZE CHROMADB
# ==========================================

@st.cache_resource
def get_chroma_client():
    return chromadb.Client()


# ==========================================
# PDF PROCESSING
# ==========================================

def process_pdf(pdf_bytes, file_hash):

    document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    chunks = []
    metadatas = []

    chunk_size = 1000
    overlap = 150

    for page_number, page in enumerate(document, start=1):

        text = page.get_text().strip()

        if not text:
            continue

        start = 0

        while start < len(text):

            end = start + chunk_size
            chunk = text[start:end].strip()

            if chunk:
                chunks.append(chunk)
                metadatas.append({
                    "page": page_number,
                    "source": "uploaded PDF"
                })

            start += chunk_size - overlap

    total_pages = len(document)
    document.close()

    if not chunks:
        raise ValueError(
            "No readable text found. Please upload a text-based PDF."
        )

    model = load_embedding_model()

    embeddings = model.encode(
        chunks,
        show_progress_bar=False
    ).tolist()

    client = get_chroma_client()

    collection_name = "core_" + file_hash[:12]

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name
    )

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=[
            f"chunk_{i}" for i in range(len(chunks))
        ]
    )

    return collection, total_pages, len(chunks)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown(
        '<div class="core-logo">CORE.</div>',
        unsafe_allow_html=True
    )

    st.caption("AI DOCUMENT ASSISTANT")

    st.divider()

    st.markdown("### Your workspace")

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"],
        help="Upload a PDF document to start chatting."
    )

    st.caption("Maximum file size: 200 MB")

    st.divider()

    if uploaded_file:

        st.markdown("### Document details")

        st.success("PDF selected")

        st.write("📄", uploaded_file.name)

        if st.button(
            "Remove document",
            use_container_width=True
        ):
            st.session_state.pop("doc_hash", None)
            st.session_state.pop("collection", None)
            st.session_state.pop("messages", None)
            st.rerun()

    st.divider()

    st.markdown("### About CORE")

    st.caption(
        "Your personal AI-powered document assistant."
    )

    st.caption(
        "Powered by RAG, ChromaDB and Groq."
    )


# ==========================================
# MAIN HEADER
# ==========================================

st.markdown(
    '<span class="core-badge">✦ INTELLIGENT DOCUMENT AI</span>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="core-logo">CORE.</div>',
    unsafe_allow_html=True
)

st.markdown(
    "## Your documents. Understood.",
)

st.markdown(
    '<p class="core-muted">'
    'Upload your PDF, explore its information and get '
    'intelligent answers with AI.'
    '</p>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "doc_hash" not in st.session_state:
    st.session_state.doc_hash = None


# ==========================================
# DOCUMENT UPLOAD AND PROCESSING
# ==========================================

if uploaded_file:

    pdf_bytes = uploaded_file.getvalue()

    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    if file_hash != st.session_state.doc_hash:

        with st.spinner(
            "CORE is reading and understanding your document..."
        ):

            try:

                collection, total_pages, total_chunks = process_pdf(
                    pdf_bytes,
                    file_hash
                )

                st.session_state.collection = collection
                st.session_state.doc_hash = file_hash
                st.session_state.messages = []

                st.session_state.total_pages = total_pages
                st.session_state.total_chunks = total_chunks

                st.success("Your document is ready!")

            except Exception as e:

                st.error(f"PDF processing failed: {e}")
                st.stop()

    if st.session_state.doc_hash == file_hash:

        st.markdown(
            f"""
            <div class="core-card">
                <span class="core-badge">DOCUMENT READY</span>
                <h3>📄 {uploaded_file.name}</h3>
                <p class="core-muted">
                    {st.session_state.total_pages} pages
                    &nbsp; • &nbsp;
                    {st.session_state.total_chunks} text chunks
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================
# CHAT INTERFACE
# ==========================================

if not uploaded_file:

    st.markdown(
        """
        <div class="core-card">
            <h2>👋 Welcome to CORE</h2>
            <p>
                Start by uploading a PDF using the sidebar.
                CORE will process your document and prepare
                it for intelligent conversations.
            </p>
            <p class="core-muted">
                Your document is the knowledge source for
                every answer.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

else:

    st.markdown("### 💬 Chat with your document")

    if not GROQ_API_KEY:

        st.error(
            "CORE is temporarily unavailable. "
            "Please try again later."
        )
        st.stop()

    # Display previous messages

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

    # Question input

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

                    model = load_embedding_model()

                    query_embedding = model.encode(
                        [question]
                    ).tolist()

                    results = st.session_state.collection.query(
                        query_embeddings=query_embedding,
                        n_results=min(
                            3,
                            st.session_state.collection.count()
                        )
                    )

                    documents = results["documents"][0]
                    metadata = results["metadatas"][0]

                    context = "\n\n".join(documents)

                    prompt = f"""
You are CORE, a helpful AI document assistant.

Answer using only the provided document context.

If the answer is not available in the context,
clearly say that the information is not available
in the PDF.

Do not invent information.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

Provide a clear, useful and accurate answer.
"""

                    groq_client = Groq(
                        api_key=GROQ_API_KEY
                    )

                    response = groq_client.chat.completions.create(
                        model="openai/gpt-oss-120b",
                        messages=[
                            {
                                "role": "user",
                                "content": prompt
                            }
                        ],
                        temperature=0.2
                    )

                    answer = (
                        response.choices[0].message.content
                    )

                    st.markdown(answer)

                    pages = sorted(set(
                        item["page"] for item in metadata
                    ))

                    st.caption(
                        "📚 Source pages: " +
                        ", ".join(map(str, pages))
                    )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:

                    st.error(
                        "Something went wrong while generating "
                        "your answer. Please try again."
                    )

                    st.caption(str(e))


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <p style="text-align:center; color:#999999;
    font-size:12px;">
        CORE — AI Document Assistant
        <br>
        Intelligence powered by RAG, ChromaDB and Groq.
    </p>
    """,
    unsafe_allow_html=True
)
