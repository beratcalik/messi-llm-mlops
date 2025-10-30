# src/eval_qa.py
import os, json, csv
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from utils_mlflow import start_run, log_params, log_metrics, log_artifacts, set_tags

DATA_PATH = "data/seed_messi_qa.jsonl"
ART_DIR = "artifacts/index"
EVAL_DIR = "artifacts/eval"
os.makedirs(EVAL_DIR, exist_ok=True)

def load_dataset(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def load_index():
    corpus = [json.loads(l) for l in open(os.path.join(ART_DIR, "corpus.jsonl"), "r", encoding="utf-8")]
    embs = np.load(os.path.join(ART_DIR, "embeddings.npy"))
    index = faiss.read_index(os.path.join(ART_DIR, "faiss.index"))
    return corpus, embs, index

def answer_question(model, index, corpus, question: str):
    q_emb = model.encode([question], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, 3)
    candidates = [corpus[i] for i in I[0]]
    sims = cosine_similarity(model.encode([question]), model.encode([c["question"] for c in candidates]))[0]
    best = candidates[int(np.argmax(sims))]
    return best["answer"], best

def main():
    data = load_dataset(DATA_PATH)
    if not data:
        raise SystemExit("Değerlendirme verisi boş. data/seed_messi_qa.jsonl dosyasını doldurun.")

    corpus, embs, index = load_index()
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    preds = []
    correct = 0
    for item in data:
        q, gold = item["question"], item["answer"]
        pred, best = answer_question(model, index, corpus, q)
        is_correct = (pred.strip().lower() == gold.strip().lower())
        correct += int(is_correct)
        preds.append({"question": q, "gold": gold, "pred": pred, "correct": int(is_correct)})

    acc = correct / len(data)

    # çıktı dosyası
    pred_path = os.path.join(EVAL_DIR, "predictions.csv")
    with open(pred_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["question", "gold", "pred", "correct"])
        w.writeheader()
        w.writerows(preds)

    # MLflow log
    with start_run("messi-llm"):
        set_tags({"project": "messi-llm", "mode": "RAG-baseline"})
        log_params({"n_items": len(data)})
        log_metrics({"accuracy": acc})
        log_artifacts([pred_path, DATA_PATH])

    print(f"Eval done. accuracy={acc:.3f}")
    print(f"Predictions saved -> {pred_path}")

if __name__ == "__main__":
    main()
