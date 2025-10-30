# src/rag_build_index.py
import os, json
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

DATA = "data/seed_messi_qa.jsonl"
OUT_DIR = "artifacts/index"

def load_pairs(path: str):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = load_pairs(DATA)
    if not rows:
        raise SystemExit("Boş veri: data/seed_messi_qa.jsonl içinde kayıt yok.")

    # Basit korpus: Soru+cevabı birlikte embed ediyoruz
    corpus = [f"Q: {r['question']}\nA: {r['answer']}" for r in rows]

    # Küçük ve hızlı bir model
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    # Embedding
    embs = model.encode(corpus, convert_to_numpy=True, show_progress_bar=False)

    # FAISS (cosine için normalize + inner product)
    faiss.normalize_L2(embs)
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)

    # Çıktıları kaydet
    np.save(os.path.join(OUT_DIR, "embeddings.npy"), embs)
    with open(os.path.join(OUT_DIR, "corpus.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    faiss.write_index(index, os.path.join(OUT_DIR, "faiss.index"))

    print(f"Index built. items={len(rows)} -> {OUT_DIR}")

if __name__ == "__main__":
    main()
