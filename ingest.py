import os
import pickle
import numpy as np
import faiss
import re
from sentence_transformers import SentenceTransformer

print("🚀 Starting ingestion...")

VAULT_PATH = "vault"
OUTPUT_DIR = "vector_store"

os.makedirs(OUTPUT_DIR, exist_ok=True)

model = SentenceTransformer("all-MiniLM-L6-v2")

documents = []
file_names = []

# -----------------------------
# SMART CHUNKING (IMPORTANT FIX)
# -----------------------------
def split_chunks(text):
    chunks = re.split(r"\n\s*\n", text)
    return [c.strip() for c in chunks if len(c.strip()) > 40]

# -----------------------------
# Read files
# -----------------------------
for file in os.listdir(VAULT_PATH):
    if file.endswith(".md"):
        path = os.path.join(VAULT_PATH, file)

        with open(path, "r", encoding="utf-8") as f:
            text = f.read()

            chunks = split_chunks(text)

            for chunk in chunks:
                documents.append(chunk)
                file_names.append(file)
                print(f"📄 Added chunk from {file}")

print(f"\n✅ Total chunks: {len(documents)}")

# -----------------------------
# Embeddings (FIXED)
# -----------------------------
embeddings = model.encode(documents, normalize_embeddings=True)
embeddings = np.array(embeddings).astype("float32")

# -----------------------------
# FAISS (COSINE SIMILARITY)
# -----------------------------
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

# -----------------------------
# SAVE
# -----------------------------
faiss.write_index(index, os.path.join(OUTPUT_DIR, "index.faiss"))

with open(os.path.join(OUTPUT_DIR, "data.pkl"), "wb") as f:
    pickle.dump((documents, file_names), f)

print("\n✅ Ingestion complete!")
print("📁 Saved index + data.pkl")