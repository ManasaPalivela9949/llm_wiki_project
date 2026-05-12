import streamlit as st
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="LLM Wiki Assistant", layout="wide")

st.title("🧠 LLM Wiki Assistant")
st.write("Ask questions from your knowledge base (FAISS + Ollama)")

# -----------------------------
# Load embedding model
# -----------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# -----------------------------
# Load FAISS index + metadata
# -----------------------------
@st.cache_resource
def load_faiss():
    index = faiss.read_index("faiss_index.bin")

    with open("metadata.pkl", "rb") as f:
        data = pickle.load(f)

    # EXPECTED FORMAT FIX
    # data should be list of dicts: [{"text":..., "source":...}, ...]
    return index, data

index, metadatas = load_faiss()

# -----------------------------
# Retrieve docs
# -----------------------------
def retrieve_docs(query, top_k=8):
    query_vec = model.encode([query])
    query_vec = np.array(query_vec).astype("float32")

    distances, indices = index.search(query_vec, top_k)

    docs = []
    sources = []

    for idx in indices[0]:
        if idx == -1:
            continue

        meta = metadatas[idx]

        # ✅ FIX: handle both dict and string safely
        if isinstance(meta, dict):
            text = meta.get("text", "")
            source = meta.get("source", "Unknown")
        else:
            text = str(meta)
            source = "Unknown"

        docs.append(text)
        sources.append(source)

    return docs, sources


# -----------------------------
# Ask Ollama
# -----------------------------
def ask_llm(context, question):
    prompt = f"""
You are a helpful assistant.

Use the context below to answer the question.

If the answer is partially available, try your best to infer it.

Context:
{context}

Question:
{question}

Answer in simple clear points:
"""

    response = ollama.chat(
        model="gemma3:1b",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]

    response = ollama.chat(
        model="gemma3:1b",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]


# -----------------------------
# User Input
# -----------------------------
query = st.text_input("Enter your question:")

if query:
    with st.spinner("🔍 Searching knowledge base..."):

        docs, sources = retrieve_docs(query)

        context = "\n\n".join(docs)

        st.subheader("📄 Retrieved Context")
        for i, (doc, src) in enumerate(zip(docs, sources)):
            st.markdown(f"**Doc {i+1} (Source: {src})**")
            st.write(doc)
            st.markdown("---")

    with st.spinner("🤖 Generating answer..."):
        answer = ask_llm(context, query)

    st.subheader("💡 Answer")
    st.write(answer)