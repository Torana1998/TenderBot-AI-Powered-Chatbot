import streamlit as st
import tempfile
import os
import json

from build_chroma import build_chroma
from query_tender import build_chain
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

st.set_page_config(page_title="TenderBot Chat UI", layout="wide")
st.title("TenderBot: Upload, Index, and Chat")

# Session states
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "chain" not in st.session_state:
    st.session_state.chain = None
if "retriever" not in st.session_state:
    st.session_state.retriever = None

# Upload JSONL
jsonl_file = st.file_uploader("Upload your parsed_documents.jsonl file", type=["jsonl"])

if jsonl_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl") as tmp_file:
        tmp_path = tmp_file.name
        tmp_file.write(jsonl_file.read())

    try:
        with open(tmp_path, "r", encoding="utf-8") as f:
            documents = [json.loads(line.strip()) for line in f if line.strip()]
        st.success(f"✅ Loaded {len(documents)} documents")

        if st.button("Build Vector Store & Start Chatbot"):
            with st.spinner("Building vector DB and chatbot..."):
                try:
                    db = build_chroma(documents, persist_directory="chroma_store")
                    chain, retriever = build_chain(db)
                    st.session_state.chain = chain
                    st.session_state.retriever = retriever
                    st.success("✅ Chatbot is ready!")
                except Exception as e:
                    st.error(f"Failed to build vector store or chain: {e}")
    except Exception as e:
        st.error(f"JSONL parsing error: {e}")

# Chat UI
if st.session_state.chain:
    st.subheader("Chat with TenderBot")

    user_input = st.text_input("Ask something about the tender documents:")
    if st.button("Ask"):
        if user_input.strip():
            with st.spinner("Thinking..."):
                try:
                    result = st.session_state.chain.invoke({"question": user_input})
                    st.markdown(f"**🧠 TenderBot:** {result}")
                    st.session_state.chat_history.append(("user", user_input))
                    st.session_state.chat_history.append(("bot", result))

                    # Show sources
                    sources = st.session_state.retriever.get_relevant_documents(user_input)
                    with st.expander("Retrieved Context"):
                        for i, doc in enumerate(sources, 1):
                            st.markdown(f"**{i}.** `{doc.metadata.get('source', 'unknown')}` (chunk {doc.metadata.get('chunk_index')})")
                            st.code(doc.page_content[:600])

                except Exception as e:
                    st.error(f"Error while querying the chatbot: {e}")
        else:
            st.warning("Please enter a question.")