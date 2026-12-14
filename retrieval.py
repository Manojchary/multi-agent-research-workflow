"""BM25 passage retrieval with an explicit zero-score empty result."""
import json, re
from pathlib import Path
from rank_bm25 import BM25Okapi
from schemas import Document, Passage, RetrievalResult

def tokenize(text: str) -> list[str]: return re.findall(r"[a-z0-9]+", text.lower())
class Retriever:
    def __init__(self, documents: list[Document]):
        if not documents: raise ValueError("corpus must not be empty")
        self.documents = documents
        self.index = BM25Okapi([tokenize(f"{d.title} {d.text}") for d in documents])
    @classmethod
    def from_jsonl(cls, path: str | Path) -> "Retriever":
        docs = [Document.model_validate_json(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        return cls(docs)
    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        if not query.strip() or top_k < 1: raise ValueError("query and positive top_k are required")
        scores = self.index.get_scores(tokenize(query)); ranked = sorted(enumerate(scores), key=lambda pair: (-float(pair[1]), pair[0]))
        selected = [(i, float(s)) for i, s in ranked if float(s) > 0][:top_k]
        passages = [Passage(document_id=self.documents[i].id, title=self.documents[i].title,
                            text=self.documents[i].text, score=score) for i, score in selected]
        return RetrievalResult(query=query, passages=passages, empty=not passages)
