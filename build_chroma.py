import json
from pathlib import Path
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.docstore.document import Document

INPUT_FILE = "parsed_documents.jsonl"
PERSIST_DIR = "chroma_store"

def load_jsonl(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f]

def sanitize_metadata(meta: dict) -> dict:
    """Ensure metadata is compatible with Chroma (no lists/dicts)."""
    clean_meta = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            clean_meta[k] = v
        elif isinstance(v, (list, dict)):
            clean_meta[k] = str(v)
        else:
            clean_meta[k] = str(v)
    return clean_meta

def build_chroma(documents, persist_directory=PERSIST_DIR):
    langchain_docs = []

    for doc in documents:
        content = doc.get("content", "").strip()
        raw_metadata = doc.get("metadata", {})

        if len(content) < 50:
            continue

        cleaned_metadata = sanitize_metadata(raw_metadata)
        langchain_docs.append(
            Document(page_content=content, metadata=cleaned_metadata)
        )

    print(f"Building Chroma with {len(langchain_docs)} documents...")

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    db = Chroma.from_documents(
        documents=langchain_docs,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    db.persist()

    print(f"Chroma DB built and persisted at: {persist_directory}")
    return db

if __name__ == "__main__":
    docs = load_jsonl(INPUT_FILE)
    print(f"Loaded {len(docs)} raw chunks from {INPUT_FILE}")
    db = build_chroma(docs)
    print(f"DB contains {db._collection.count()} vectors")

#run this in terminal: pip3 install langchain-community chromadb sentence-transformers
#run: python3 -m pip install -U langchain-huggingface
#run: python3 build_chroma.py