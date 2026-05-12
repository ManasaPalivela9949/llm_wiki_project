# 🧠 LLM Wiki Assistant

An AI-powered document question-answering assistant built using Python, Streamlit, FAISS, Sentence Transformers, and Ollama.

This project allows users to upload or store documents and ask questions in natural language. The system retrieves relevant content using vector search and generates answers using a local Large Language Model (LLM).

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
```

---

# ⚙️ Installation

## 1️⃣ Clone Repository

```bash
git clone https://github.com/ManasaPalivela9949/llm_wiki_project.git
cd llm_wiki_project
```

---

## 2️⃣ Create Virtual Environment

```bash
python -m venv venv
```

---

## 3️⃣ Activate Virtual Environment

### Windows

```bash
venv\Scripts\activate
```

---

## 4️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ How to Run the Project

## Step 1: Install Ollama

Download and install Ollama from:

https://ollama.com

---

## Step 2: Run LLM Model

Start a supported model:

```bash
ollama run llama3.2:3b
```

You can also use:
- mistral
- qwen2.5
- llama3

---

## Step 3: Run Streamlit Application

```bash
streamlit run app.py
```

---

## Step 4: Open in Browser

Streamlit will automatically open at:

```text
http://localhost:8501
```

Now users can ask questions from their custom documents.

---

# 🧪 Example Use Cases

- AI-powered document assistant
- Pega workflow documentation assistant
- Internal company knowledge assistant
- Research assistant
- Offline LLM search system
- FAQ chatbot

---

# 📸 Future Enhancements

- PDF upload support
- Chat history
- Multiple document indexing
- Voice input
- Authentication system
- Cloud deployment

---

# 👩‍💻 Author

Manasa Palivela

GitHub:
https://github.com/ManasaPalivela9949

---

# ⭐ Support

If you like this project, consider giving it a star on GitHub.