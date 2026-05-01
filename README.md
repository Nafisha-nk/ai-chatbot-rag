# AI RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions based on your own documents. Built with LangChain, FAISS, HuggingFace embeddings, and Streamlit.

## ✨ Features

- Load and index `.txt` documents
- Retrieve the most relevant sentence for factual questions
- Interactive Streamlit UI
- Fully local – no API keys required

## 📁 Project Structure

```
ai-chatbot-rag/
├── data/
│   └── documents.txt          # Your knowledge base
├── embeddings/
│   └── faiss_index/           # Generated FAISS index (auto-created)
├── ingest.py                  # Builds the FAISS index from documents
├── app.py                     # Terminal chatbot (with Flan-T5)
├── app_ui.py                  # Streamlit UI (extraction-based)
├── requirements.txt
├── .gitignore
└── README.md
```

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd ai-chatbot-rag
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate      # Linux/macOS
venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your documents

Edit `data/documents.txt` and add any content you want the chatbot to know about.  
*The file already contains example topics (AI, ML, geography, science).*

### 5. Build the FAISS index

```bash
python ingest.py
```

This will split your text into chunks, create embeddings, and save the index in `embeddings/faiss_index/`.

### 6. Run the chatbot

**Streamlit UI (recommended):**

```bash
streamlit run app_ui.py
```

**Terminal version:**

```bash
python app.py
```

## 🧠 How It Works

1. **Ingestion** – `ingest.py` reads `documents.txt`, splits it into sentences, converts them into vector embeddings, and stores them in a FAISS index.  
2. **Retrieval** – When you ask a question, the app finds the most similar sentence from the index.  
3. **Answering** – The Streamlit UI (`app_ui.py`) uses a keyword-matching extraction method to return the most relevant sentence. The terminal app (`app.py`) uses a Flan-T5 model to generate an answer (but may echo prompts).

## 📦 Dependencies

```
streamlit
langchain
langchain-community
faiss-cpu
sentence-transformers
transformers
torch
huggingface-hub
```

See `requirements.txt` for pinned versions.

## 🔧 Configuration

- **Index location:** Change `embeddings/faiss_index` in `ingest.py` and `app_ui.py` if needed.  
- **Document source:** Edit `data/documents.txt` or modify the path in `ingest.py`.  
- **Retrieval count:** In `app_ui.py`, the retriever uses `search_kwargs={"k": 1}` to fetch the top match. You can increase `k` for more context.

## 🛠️ Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError` for `torchvision` | Ignore – it's a harmless warning from the transformers library. |
| "I don't know" for every query | Rebuild the index (`python ingest.py`) after checking `documents.txt` has content and the `faiss_index` folder is deleted first. |
| Streamlit app shows no response | Make sure the FAISS index is created and the path is correct. |

## 📄 License

This project is for educational purposes. Feel free to use and modify.

---

Made with [Streamlit](https://streamlit.io), [LangChain](https://langchain.com), and [HuggingFace](https://huggingface.co).
