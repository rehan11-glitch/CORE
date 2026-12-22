
import streamlit as st
import fitz
import chromadb
import hashlib
import os

from groq import Groq
from sentence_transformers import SentenceTransformer


# -------------------------------
# CORE PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="CORE | AI Document Assistant",
    page_icon="📄",
    layout="wide"
)

st.title("CORE")
st.subheader("AI Document Assistant")
st.caption("Upload a document. Ask questions. Get intelligent answers.")

# -------------------------------
# LOAD EMBEDDING MODEL
# -------------------------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


with st.spinner("Loading AI embedding model..."):
    model = load_embedding_model()


# -------------------------------
# SESSION STATE
# -------------------------------

if "collection" not in st.session_state:
    st.session_state.collection = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "file_hash" not in st.session_state:
    st.session_state.file_hash = None


# -------------------------------
# SIDEBAR
# -------------------------------

st.sidebar.title("CORE Settings")

api_key = st.sidebar.text_input(
    "Groq API Key",
    type="password",
    help="Enter your Groq API key."
)

st.sidebar.caption("Your API key is not stored in the project.")

uploaded_file = st.sidebar.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

# -------------------------------
# PDF EXTRACTION
# -------------------------------

if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()
    current_hash = hashlib.md5(pdf_bytes).hexdigest()

    if current_hash != st.session_state.file_hash:

        with st.spinner("Reading and processing your PDF..."):

            try:
                document = fitz.open(
                    stream=pdf_bytes,
                    filetype="pdf"
                )

                full_text = ""

                for page in document:
                    full_text += page.get_text() + "\n"

                total_pages = len(document)
                document.close()

                if not full_text.strip():
                    st.error("No readable text found in this PDF.")
                    st.stop()

                # TEXT CHUNKING
                chunk_size = 1000
                overlap = 150

                chunks = []
                start = 0

                while start < len(full_text):
                    end = start + chunk_size
                    chunks.append(full_text[start:end])
                    start += chunk_size - overlap

                # GENERATE EMBEDDINGS
                embeddings = model.encode(chunks)

                # CREATE VECTOR DATABASE
                chroma_client = chromadb.Client()

                collection = chroma_client.create_collection(
                    name="core_document"
                )

                collection.add(
                    documents=chunks,
                    embeddings=embeddings.tolist(),
                    ids=[
                        f"chunk_{i}"
                        for i in range(len(chunks))
                    ]
                )

                st.session_state.collection = collection
                st.session_state.chroma_client = chroma_client
                st.session_state.file_hash = current_hash
                st.session_state.messages = []

                st.success("PDF processed successfully!")

            except Exception as e:
                st.error(f"PDF processing error: {e}")

    if st.session_state.collection is not None:
        st.sidebar.success("Document ready for questions!")

# -------------------------------
# DISPLAY DOCUMENT STATUS
# -------------------------------

if st.session_state.collection is None:

    st.info("Upload a PDF from the sidebar to start chatting.")

else:

    st.success(
        f"Your document is ready! "
        f"{st.session_state.collection.count()} chunks indexed."
    )

    # DISPLAY CHAT HISTORY
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # CHAT INPUT
    query = st.chat_input("Ask anything about your document...")

    if query:

        if not api_key:
            st.warning("Please enter your Groq API key in the sidebar.")
            st.stop()

        st.session_state.messages.append(
            {"role": "user", "content": query}
        )

        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):

            with st.spinner("CORE is thinking..."):

                try:
                    # QUERY EMBEDDING
                    query_embedding = model.encode(
                        [query]
                    ).tolist()

                    # RETRIEVE RELEVANT CHUNKS
                    results = st.session_state.collection.query(
                        query_embeddings=query_embedding,
                        n_results=3
                    )

                    context = "\n\n".join(
                        results["documents"][0]
                    )

                    # PROMPT
                    prompt = f"""
You are CORE, a helpful AI PDF assistant.

Answer using only the context below.

If the answer is not available in the context,
say that the information is not available in the PDF.

Context:
{context}

Question:
{query}

Answer:
"""

                    # GROQ CONNECTION
                    groq_client = Groq(api_key=api_key)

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

                    answer = response.choices[0].message.content

                    st.markdown(answer)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer
                        }
                    )

                except Exception as e:
                    st.error(f"AI response error: {e}")

# -------------------------------
# FOOTER
# -------------------------------

st.divider()

st.caption(
    "CORE — AI Document Assistant | Powered by RAG, ChromaDB and Groq"
)
