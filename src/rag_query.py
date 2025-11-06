# src/rag_query.py
import os
import json
import numpy as np
import faiss
import argparse
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

ART_DIR = "artifacts/index"

def load_index():
    corpus = [json.loads(line) for line in open(os.path.join(ART_DIR, "corpus.jsonl"), "r", encoding="utf-8")]
    embs = np.load(os.path.join(ART_DIR, "embeddings.npy"))
    index = faiss.read_index(os.path.join(ART_DIR, "faiss.index"))
    return corpus, embs, index

# ---- NEW: model cache + embed_query (repo bunu import edecek) ----
@lru_cache(maxsize=1)
def _get_model() -> SentenceTransformer:
    # İndeksi oluştururken kullandığın modelle birebir aynı olmalı
    # (senin kodunda all-MiniLM-L6-v2 kullanılıyor)
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def embed_query(text: str) -> np.ndarray:
    """
    Sorgu için embedding üretir ve L2 normalize eder.
    Repo (FaissIndexRepository) bu fonksiyonu çağırıyor.
    Dönüş: shape (dim,), dtype float32
    """
    model = _get_model()
    vec = model.encode([text], convert_to_numpy=True)[0]  # (dim,)
    vec = vec.astype("float32", copy=False)
    faiss.normalize_L2(vec.reshape(1, -1))  # in-place normalize
    return vec

# ---------------------------------------------------------------

def query_model(question: str):
    model = _get_model()
    corpus, embs, index = load_index()

    q_emb = model.encode([question], convert_to_numpy=True)
    q_emb = q_emb.astype("float32", copy=False)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, 3)

    # En iyi eşleşme
    candidates = [corpus[i] for i in I[0]]
    sims = cosine_similarity(model.encode([question]), model.encode([c["question"] for c in candidates]))[0]
    best = candidates[int(np.argmax(sims))]

    print(f"Soru: {question}")
    print(f"Tahmin: {best['answer']}")
    print(f"(Kaynak: {best['source']})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", required=True, help="Messi hakkında bir soru girin")
    args = parser.parse_args()
    query_model(args.question)
