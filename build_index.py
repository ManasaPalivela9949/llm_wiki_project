import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

print("🚀 Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# -----------------------------
# YOUR DOCUMENTS (replace later with Obsidian/PDFs)
# -----------------------------
docs = [
    "Pega is a workflow automation tool.",
    "Case lifecycle has stages like create, resolve.",
    "FAISS is used for similarity search in AI systems."
]

metadatas = [
    {"text": docs[0], "source": "pega.md"},
    {"text": docs[1], "source": "workflow.md"},
    {"text": docs[2], "source": "faiss.md"}
]

print("🔍 Creating embeddings...")
embeddings = model.encode(docs)
embeddings = np.array(embeddings).astype("float32")

print("📦 Building FAISS index...")
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

print("💾 Saving files...")
faiss.write_index(index, "faiss_index.bin")

with open("metadata.pkl", "wb") as f:
    pickle.dump(metadatas, f)

print("✅ DONE: FAISS index created successfully!")