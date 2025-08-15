from typing import List, Optional
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from config import CFG

try:
    from FlagEmbedding import FlagReranker  # optional reranker
except Exception:
    FlagReranker = None

class Retriever:
    def __init__(self):
        self.vs = Chroma(persist_directory=CFG.vectordb_dir, embedding_function=HuggingFaceEmbeddings(model_name=CFG.embedding_model))
        self.reranker = FlagReranker(CFG.reranker) if (CFG.reranker and FlagReranker is not None) else None

    def search(self, query: str, k: int = 4):
        docs = self.vs.similarity_search_with_score(query, k=8)
        if self.reranker is None:
            return sorted(docs, key=lambda x: x[1])[:k]
        pairs = [(query, d[0].page_content) for d in docs]
        scores = self.reranker.compute_score(pairs)
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)[:k]
        return [(d, s) for (d, _), s in ranked]
