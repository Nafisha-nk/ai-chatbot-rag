# ingest.py
import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter

with open("data/documents.txt", "r", encoding="utf-8") as f:
    text = f.read()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", ".", " ", ""]
)

chunks = text_splitter.split_text(text)
print(f"✅ Created {len(chunks)} chunks")

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
os.makedirs("embeddings/faiss_index", exist_ok=True)

db = FAISS.from_texts(chunks, embeddings)
db.save_local("embeddings/faiss_index")
print(f"✅ FAISS index saved with {db.index.ntotal} vectors")