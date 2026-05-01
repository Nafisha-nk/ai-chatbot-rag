# debug_index.py
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = FAISS.load_local("embeddings/faiss_index", embeddings, allow_dangerous_deserialization=True)

# Test 3 different queries
queries = ["types of ML", "capital of India", "colors of rainbow"]

for q in queries:
    docs = db.similarity_search(q, k=2)
    print(f"\n🔍 Query: {q}")
    for i, doc in enumerate(docs):
        print(f"   Doc {i+1}: {doc.page_content[:100]}")