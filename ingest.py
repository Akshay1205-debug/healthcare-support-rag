import os, glob
from typing import List
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from config import CFG

def load_documents(data_dir: str) -> List:
    docs = []
    for path in glob.glob(os.path.join(data_dir, "**/*"), recursive=True):
        if os.path.isdir(path):
            continue
        lower = path.lower()
        if lower.endswith((".txt", ".md")):
            docs.extend(TextLoader(path, encoding="utf-8").load())
        elif lower.endswith(".pdf"):
            docs.extend(PyPDFLoader(path).load())
    return docs

def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CFG.chunk_size, chunk_overlap=CFG.chunk_overlap
    )
    return splitter.split_documents(docs)

def build_vectorstore(splits):
    embeddings = HuggingFaceEmbeddings(model_name=CFG.embedding_model)
    os.makedirs(CFG.vectordb_dir, exist_ok=True)
    vs = Chroma.from_documents(splits, embedding=embeddings, persist_directory=CFG.vectordb_dir)
    vs.persist()
    return vs

if __name__ == "__main__":
    docs = load_documents("data")
    if not docs:
        print("No documents found in ./data. Add PDFs/TXT/MD files and rerun.")
        raise SystemExit(0)
    splits = chunk_documents(docs)
    vs = build_vectorstore(splits)
    print("Vector store built at:", CFG.vectordb_dir)
