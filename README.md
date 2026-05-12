# 🧠 LLM Wiki Assistant

An AI-powered document question-answering assistant built using Python, Streamlit, FAISS, Sentence Transformers, and Ollama.

This project allows users to upload or store documents and ask questions in natural language. The system retrieves relevant content using vector search and generates answers using a local LLM.

---

# 🚀 Features

- 📄 Ask questions from your custom documents
- 🔍 Semantic search using FAISS vector database
- 🤖 Local LLM integration with Ollama
- ⚡ Fast document retrieval
- 🖥️ Interactive Streamlit UI
- 🧠 Embedding generation using Sentence Transformers
- 📚 Knowledge-base powered responses

---

# 🛠️ Technologies Used

- Python
- Streamlit
- FAISS
- Ollama
- Sentence Transformers
- NumPy
- Pickle

---

# 📂 Project Structure

```text
llm_wiki_project/
│
├── app.py                 # Streamlit frontend
├── query.py               # Query processing logic
├── create_index.py        # FAISS index creation
├── documents/             # Knowledge base documents
├── faiss_index/           # Saved FAISS vector index
├── requirements.txt       # Project dependencies
├── README.md              # Project documentation
└── venv/                  # Virtual environment (ignored)