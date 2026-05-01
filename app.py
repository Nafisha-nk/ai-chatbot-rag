from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline

# -----------------------------
# 1. Load embeddings
# -----------------------------
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# -----------------------------
# 2. Load FAISS index
# -----------------------------
db = FAISS.load_local(
    "embeddings/faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)
retriever = db.as_retriever()

# -----------------------------
# 3. Load LLM
# -----------------------------
pipe = pipeline(
    "text-generation",
    model="google/flan-t5-base",
    max_new_tokens=200
)
llm = HuggingFacePipeline(pipeline=pipe)

# -----------------------------
# 4. Create RAG chain
# -----------------------------
qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# -----------------------------
# 5. Chat loop
# -----------------------------
print("\n💬 AI RAG Chatbot ready! Type 'exit' to quit.\n")

while True:
    query = input("You: ")
    if query.lower() in ["exit", "quit"]:
        print("Goodbye! 👋")
        break
    
    answer = qa.run(query)
    print(f"Bot: {answer}\n")