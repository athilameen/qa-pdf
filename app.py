import os
os.environ["ANONYMIZED_TELEMETRY"] = "FALSE"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import streamlit as st
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import uuid
import time

st.set_page_config(page_title="PDF Q&A", layout="wide")
st.title("📄 Ask Questions About Your PDF")

PERSIST_DIR = "chroma_db"

@st.cache_resource
def get_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def get_collection():
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    return client.get_or_create_collection("pdf_collection")

embedder = get_embedder()
collection = get_collection()

def extract_pdf_text(file) -> str:
    reader = PdfReader(file)
    parts = []
    for p in reader.pages:
        parts.append(p.extract_text() or "")
    return "\n".join(parts).strip()

def chunk_text(text, chunk_size=700, overlap=80):
    if not text:
        return []
    out, i, n = [], 0, len(text)
    while i < n:
        j = min(i + chunk_size, n)
        out.append(text[i:j].strip())
        i = max(j - overlap, 0)
    return [c for c in out if c]

def reset_collection():
    try:
        collection.delete(where={})
    except Exception:
        pass

# --- Debug panel (collapsible)
with st.expander("ℹ️ Debug"):
    st.write("Collection count (before upload):", collection.count())

if "current_upload_key" not in st.session_state:
    st.session_state.current_upload_key = None

uploaded_pdf = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_pdf is not None:
    key = f"{uploaded_pdf.name}:{uploaded_pdf.size}"
    if st.session_state.current_upload_key != key:
        st.session_state.current_upload_key = key
        with st.spinner("Reading and indexing your PDF... (first run may download the embedding model)"):
            text = extract_pdf_text(uploaded_pdf)
            if not text:
                st.error("Could not extract text (maybe scanned; OCR not enabled).")
                st.stop()

            chunks = chunk_text(text)
            if not chunks:
                st.error("No text chunks produced.")
                st.stop()

            reset_collection()

            upload_id = str(uuid.uuid4())
            ids = [f"{upload_id}-{i}" for i in range(len(chunks))]
            embs = embedder.encode(chunks, batch_size=32, show_progress_bar=False)
            embs = [e.tolist() for e in embs]
            collection.add(documents=chunks, embeddings=embs, ids=ids)

        st.success(f"✅ Loaded {len(chunks)} chunks from your PDF.")

with st.expander("ℹ️ Debug"):
    st.write("Collection count (after upload):", collection.count())

# --- Q&A
if collection.count() == 0:
    st.info("Upload a PDF to begin.")
else:
    query = st.text_input("Ask a question about the PDF")
    if query:
        with st.spinner("Searching…"):
            try:
                qv = embedder.encode(query).tolist()
                results = collection.query(query_embeddings=[qv], n_results=5)
            except Exception as e:
                st.error(f"Query failed: {e}")
                results = None

        st.subheader("📌 Top Matches")

        if not results or not results.get("ids") or len(results["ids"]) == 0 or len(results["ids"][0]) == 0:
            st.write("No relevant chunks found (try a broader question).")
        else:
            docs = results.get("documents", [[]])[0] or []
            for i, doc in enumerate(docs, 1):
                with st.expander(f"Match #{i}"):
                    st.write(doc)
