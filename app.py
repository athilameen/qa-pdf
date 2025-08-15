import streamlit as st
import chromadb
from chromadb.config import Settings
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import uuid, os

st.set_page_config(page_title="PDF Q&A", layout="wide")
st.title("📄 Ask Questions About Your PDF")

# ---- Persistence directory inside the repo (persists if Space persistence is on)
PERSIST_DIR = os.path.join(os.getcwd(), "chroma_db")

@st.cache_resource
def get_embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def get_chroma():
    client = chromadb.Client(
        Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory=PERSIST_DIR,
        )
    )
    return client.get_or_create_collection("pdf_collection"), client

embedder = get_embedder()
collection, client = get_chroma()

def extract_pdf_text(file) -> str:
    reader = PdfReader(file)
    parts = []
    for p in reader.pages:
        parts.append((p.extract_text() or ""))
    return "\n".join(parts).strip()

def chunk_text(text, chunk_size=700, overlap=80):
    if not text:
        return []
    out = []
    i, n = 0, len(text)
    while i < n:
        j = min(i + chunk_size, n)
        out.append(text[i:j].strip())
        i = j - overlap
        if i < 0:
            i = 0
    return [c for c in out if c]

def reset_collection():
    try:
        collection.delete(where={})
        client.persist()
    except Exception:
        pass

if "current_upload_key" not in st.session_state:
    st.session_state.current_upload_key = None

uploaded_pdf = st.file_uploader("Upload a PDF", type="pdf")
if uploaded_pdf is not None:
    key = f"{uploaded_pdf.name}:{uploaded_pdf.size}"
    if st.session_state.current_upload_key != key:
        st.session_state.current_upload_key = key
        with st.spinner("Reading and indexing your PDF..."):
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
            client.persist()

        st.success(f"✅ Loaded {len(chunks)} chunks from your PDF.")

if collection.count() == 0:
    st.info("Upload a PDF to begin.")
else:
    query = st.text_input("Ask a question about the PDF")
    if query:
        with st.spinner("Searching…"):
            qv = embedder.encode(query).tolist()
            results = collection.query(query_embeddings=[qv], n_results=5)

        st.subheader("📌 Top Matches")
        docs = results.get("documents", [[]])[0]
        if not docs:
            st.write("No relevant chunks found.")
        else:
            for i, doc in enumerate(docs, 1):
                with st.expander(f"Match #{i}"):
                    st.write(doc)
