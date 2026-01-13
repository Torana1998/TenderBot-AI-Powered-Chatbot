from pathlib import Path
import pandas as pd
import json
from langchain_docling import DoclingLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_core.documents import Document
import hashlib

#CONFIGURATION
DATA_DIR = "/Users/torana/Documents/tender-bot-r4/data"
SUPPORTED_EXTS = {".pdf", ".docx", ".xlsx", ".xls"}
OUTPUT_FILE = "parsed_documents.jsonl"

#CHUNKING
text_splitter = CharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=150
)

def convert_xls_to_xlsx(xls_path: Path) -> Path:
    xlsx_path = xls_path.with_suffix('.xlsx')
    try:
        df = pd.read_excel(xls_path, engine='xlrd')
        df.to_excel(xlsx_path, index=False)
        print(f"[XLS->XLSX] {xls_path.name} -> {xlsx_path.name}")
        return xlsx_path
    except Exception as e:
        print(f"[Failed XLS Conversion] {xls_path.name}: {e}")
        return None

def hash_doc_id(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]

def load_documents():
    print(f"\n Scanning folder: {DATA_DIR}")
    all_files = list(Path(DATA_DIR).rglob("*"))
    doc_files = [f for f in all_files if f.suffix.lower() in SUPPORTED_EXTS and f.is_file()]
    print(f" Found {len(doc_files)} supported files\n")

    with open(OUTPUT_FILE, "w") as f_out:
        for file_path in doc_files:
            ext = file_path.suffix.lower()

            if ext == ".xls":
                file_path = convert_xls_to_xlsx(file_path)
                if file_path is None:
                    continue

            try:
                loader = DoclingLoader(str(file_path))
                docs = loader.load()
                print(f"Loaded {len(docs)} raw docs from {file_path.name}")

                # Combine all chunks into one text for global chunking
                joined_text = "\n\n".join([doc.page_content for doc in docs])
                doc_id = hash_doc_id(joined_text)

                print(f" Total chars: {len(joined_text)} | Generating chunks...")

                # Metadata traceability
                combined_meta = {
                    "doc_id": doc_id,
                    "source": file_path.name,
                    "source_pages": [doc.metadata.get("page") for doc in docs if "page" in doc.metadata],
                }

                combined_doc = Document(page_content=joined_text, metadata=combined_meta)
                chunked_docs = text_splitter.split_documents([combined_doc])
                print(f" Split into {len(chunked_docs)} chunks\n")

                for i, chunk in enumerate(chunked_docs):
                    enriched_meta = chunk.metadata or {}
                    enriched_meta.update({
                        "chunk_index": i
                    })
                    record = {
                        "content": chunk.page_content,
                        "metadata": enriched_meta
                    }
                    f_out.write(json.dumps(record) + "\n")

            except Exception as e:
                print(f"[ ERROR] Failed processing {file_path.name}: {e}\n")

    print(f" Done — All parsed & chunked documents saved to: {OUTPUT_FILE}\n")

if __name__ == "__main__":
    load_documents()