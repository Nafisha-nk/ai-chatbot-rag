"""Streamlit RAG Chatbot - Extraction-based approach"""
import streamlit as st
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

st.set_page_config(page_title="AI RAG Chatbot", layout="wide")
st.title("💬 AI RAG Chatbot")
st.write("Ask questions from your documents")

@st.cache_resource
def load_db():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    db = FAISS.load_local(
        "embeddings/faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )
    return db

db = load_db()
retriever = db.as_retriever(search_kwargs={"k": 1})

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

query = st.chat_input("Ask something...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.write(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            # Retrieve the most relevant document
            docs = retriever.invoke(query)
            
            if docs:
                doc_text = docs[0].page_content
                
                # Simple extraction: find the sentence most relevant to the query
                # Split into sentences
                sentences = doc_text.replace('\n', ' ').split('. ')
                
                # Look for sentences containing key terms from the query
                query_words = query.lower().split()
                best_sentence = ""
                best_score = 0
                
                for sentence in sentences:
                    score = sum(1 for word in query_words if word in sentence.lower())
                    if score > best_score:
                        best_score = score
                        best_sentence = sentence.strip()
                
                if best_sentence and best_score > 0:
                    answer = best_sentence
                else:
                    answer = "I don't know"
            else:
                answer = "I don't know"
            
            st.write(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})