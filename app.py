import streamlit as st
import fitz
import chromadb
import hashlib
from sentence_transformers import SentenceTransformer
from groq import Groq

st.set_page_config(page_title="CORE | AI Document Assistant", page_icon="◖", layout="wide", initial_sidebar_state="expanded")

# Load the shared visual system. The theme follows the user's OS/browser preference.
with open("core_theme.css", "r", encoding="utf-8") as theme_file:
    st.markdown(f"<style>{theme_file.read()}</style>", unsafe_allow_html=True)

try:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
except Exception:
    GROQ_API_KEY = ""

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def get_chroma_client():
    return chromadb.Client()

def process_pdf(pdf_bytes, file_hash):
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    chunks, metadatas = [], []
    chunk_size, overlap = 1000, 150

    for page_number, page in enumerate(document, start=1):
        text = page.get_text().strip()
        if not text:
            continue
        start = 0
        while start < len(text):
            chunk = text[start:start + chunk_size].strip()
            if chunk:
                chunks.append(chunk)
                metadatas.append({"page": page_number, "source": "uploaded PDF"})
            start += chunk_size - overlap

    total_pages = len(document)
    document.close()
    if not chunks:
        raise ValueError("No readable text found. Please upload a text-based PDF.")

    model = load_embedding_model()
    embeddings = model.encode(chunks, show_progress_bar=False).tolist()
    client = get_chroma_client()
    collection_name = "core_" + file_hash[:12]
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    collection = client.create_collection(name=collection_name)
    collection.add(documents=chunks, embeddings=embeddings, metadatas=metadatas,
                   ids=[f"chunk_{i}" for i in range(len(chunks))])
    return collection, total_pages, len(chunks)

# Sidebar / workspace
with st.sidebar:
    st.markdown('<div class="core-brand"><img src="/app/static/core-c-mark.svg"><span class="core-wordmark">CORE</span></div><div class="core-kicker">AI DOCUMENT ASSISTANT</div>', unsafe_allow_html=True)
    st.divider()
    st.markdown("### Workspace")
    uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"], help="Upload a PDF document to start chatting.")
    st.caption("Maximum file size: 200 MB")
    if uploaded_file:
        st.divider()
        st.markdown("### Document details")
        st.success("PDF selected")
        st.write("📄", uploaded_file.name)
        if st.button("Remove document", use_container_width=True):
            for key in ("doc_hash", "collection", "messages", "total_pages", "total_chunks"):
                st.session_state.pop(key, None)
            st.rerun()
    st.divider()
    st.markdown("### About CORE")
    st.caption("Your personal AI-powered document assistant.")
    st.caption("Powered by RAG, ChromaDB and Groq.")

# Main brand header
st.markdown('<section class="core-hero"><div class="core-brand"><img src="/app/static/core-c-mark.svg"><span class="core-wordmark">CORE</span></div><div class="core-kicker">INTELLIGENT DOCUMENT WORKSPACE</div><h2 style="margin-top:22px">Your documents. Understood.</h2><p class="core-muted">Upload a document, explore its information and get clear answers grounded in your files.</p></section>', unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "doc_hash" not in st.session_state:
    st.session_state.doc_hash = None

if uploaded_file:
    pdf_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()
    if file_hash != st.session_state.doc_hash:
        with st.spinner("CORE is reading and understanding your document..."):
            try:
                collection, total_pages, total_chunks = process_pdf(pdf_bytes, file_hash)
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
        st.markdown(f"""<div class="core-card"><span class="core-badge">DOCUMENT READY</span><h3>📄 {uploaded_file.name}</h3><p class="core-muted">{st.session_state.total_pages} pages &nbsp; · &nbsp; {st.session_state.total_chunks} text chunks</p></div>""", unsafe_allow_html=True)

    st.markdown("### Conversation")
    if not GROQ_API_KEY:
        st.error("CORE is temporarily unavailable. Please try again later.")
        st.stop()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask anything about your document...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("CORE is thinking..."):
                try:
                    model = load_embedding_model()
                    query_embedding = model.encode([question]).tolist()
                    results = st.session_state.collection.query(
                        query_embeddings=query_embedding,
                        n_results=min(3, st.session_state.collection.count()))
                    documents = results["documents"][0]
                    metadata = results["metadatas"][0]
                    context = "\\n\\n".join(documents)
                    prompt = f"""You are CORE, a helpful AI document assistant.
Answer using only the provided document context. If the answer is not available,
clearly say that the information is not available in the PDF. Do not invent information.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

Provide a clear, useful and accurate answer."""
                    groq_client = Groq(api_key=GROQ_API_KEY)
                    response = groq_client.chat.completions.create(
                        model="openai/gpt-oss-120b",
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.2)
                    answer = response.choices[0].message.content
                    st.markdown(answer)
                    pages = sorted(set(item["page"] for item in metadata))
                    st.caption("Source pages: " + ", ".join(map(str, pages)))
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error("Something went wrong while generating your answer. Please try again.")
                    st.caption(str(e))
else:
    st.markdown('<div class="core-card"><span class="core-badge">READY WHEN YOU ARE</span><h3>Start with a document</h3><p class="core-muted">Upload a PDF from the workspace panel. CORE will prepare its content for an intelligent, document-grounded conversation.</p></div>', unsafe_allow_html=True)

st.divider()
st.markdown('<p class="core-muted" style="text-align:center;font-size:12px;letter-spacing:.04em">CORE — AI DOCUMENT ASSISTANT · INTELLIGENCE, IN ITS ELEMENT.</p>', unsafe_allow_html=True)
