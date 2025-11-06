# src/repositories/index_repo.py
from typing import List
from pathlib import Path
from ..domain.types import RetrievedDoc

class IndexRepository:
    def search(self, query: str, top_k: int = 5) -> List[RetrievedDoc]:
        raise NotImplementedError

class FaissIndexRepository(IndexRepository):
    def __init__(self, root: Path | None = None):
        self.root = Path(root or ".").resolve()
        self.index_dir = self.root / "artifacts" / "index"
        self._loaded = False
        self._faiss = None
        self._emb_dim = None
        self._corpus = None

    def _load(self):
        if self._loaded:
            return
        import json, faiss

        print(f"[FAISS] Loading index from: {self.index_dir}")

        with open(self.index_dir / "corpus.jsonl", "r", encoding="utf-8") as f:
            self._corpus = [json.loads(line) for line in f]

        self._faiss = faiss.read_index(str(self.index_dir / "faiss.index"))
        self._emb_dim = self._faiss.d
        print(f"[FAISS] Index dim = {self._emb_dim}, corpus_size = {len(self._corpus)}")

        self._loaded = True

    def _embed(self, text: str):
        import numpy as np
        from ..rag_query import embed_query  # senin helper

        vec = embed_query(text)
        if getattr(vec, "dtype", None) != "float32":
            vec = vec.astype("float32")

        if vec.shape[-1] != self._emb_dim:
            print(
                f"[WARN] Embedding dim mismatch: got {vec.shape[-1]} vs index {self._emb_dim}. "
                f"Using fallback random vec (temporary)."
            )
            rng = np.random.default_rng(abs(hash(text)) % (2**32))
            vec = rng.normal(size=(self._emb_dim,), loc=0.0, scale=1.0).astype("float32")
        return vec

    def search(self, query: str, top_k: int = 5) -> List[RetrievedDoc]:
        self._load()
        qvec = self._embed(query)
        D, I = self._faiss.search(qvec.reshape(1, -1), top_k)
        results: List[RetrievedDoc] = []
        for idx, score in zip(I[0], D[0]):
            item = self._corpus[idx]

            # Metni akıllı şekilde derle: yoksa question/answer/source'tan oluştur
            text = (
                item.get("text")
                or item.get("content")
                or item.get("context")
                or item.get("passage")
                or (
                    f"Soru: {item.get('question', '')}\n"
                    f"Cevap: {item.get('answer', '')}\n"
                    f"Kaynak: {item.get('source', '')}"
                )
                or ""
            )

            doc_id = str(item.get("id", idx))
            results.append(
                RetrievedDoc(
                    id=doc_id,
                    score=float(score),
                    text=text,
                )
            )
        return results
