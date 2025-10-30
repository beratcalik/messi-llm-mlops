# src/eval_qa.py
import os, json, csv, time
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, classification_report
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

def norm(s: str) -> str:
    return (s or "").strip().lower()

def main():
    data = load_dataset(DATA_PATH)
    if not data:
        raise SystemExit("Değerlendirme verisi boş. data/seed_messi_qa.jsonl dosyasını doldurun.")

    corpus, embs, index = load_index()
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    start_ts = time.time()
    preds, rows_pred = [], []
    y_true, y_pred = [], []
    correct = 0

    for item in data:
        q, gold = item["question"], item["answer"]
        pred, best = answer_question(model, index, corpus, q)

        y_true.append(norm(gold))
        y_pred.append(norm(pred))

        is_correct = (norm(pred) == norm(gold))
        correct += int(is_correct)
        rows_pred.append({"question": q, "gold": gold, "pred": pred, "correct": int(is_correct)})

    # metrics
    acc = correct / len(data)
    # multi-class string labels için weighted macro iyi bir başlangıçtır
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    eval_time = time.time() - start_ts

    # artefaktlar
    pred_path = os.path.join(EVAL_DIR, "predictions.csv")
    with open(pred_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["question", "gold", "pred", "correct"])
        w.writeheader()
        w.writerows(rows_pred)

    # confusion matrix'i csv olarak kaydet
    labels = sorted(list({*y_true, *y_pred}))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_path = os.path.join(EVAL_DIR, "confusion_matrix.csv")
    with open(cm_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([""] + labels)
        for i, row in enumerate(cm.tolist()):
            w.writerow([labels[i]] + row)

    # classification report (metin)
    cr_txt = classification_report(y_true, y_pred, zero_division=0)
    cr_path = os.path.join(EVAL_DIR, "classification_report.txt")
    with open(cr_path, "w", encoding="utf-8") as f:
        f.write(cr_txt)

    # MLflow log
    with start_run("messi-llm"):
        # Jenkins’ten tag’ler (varsa) + anlamlı run name
        set_tags({
            "project": "messi-llm",
            "mode": "RAG-baseline",
            "mlflow.runName": f"build-{os.getenv('BUILD_NUMBER', 'local')}",
            "git.commit": os.getenv("GIT_COMMIT", ""),
            "git.branch": os.getenv("GIT_BRANCH", ""),
        })
        log_params({"n_items": len(data)})
        log_metrics({
            "accuracy": acc,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "eval_time_sec": eval_time,
        })
        log_artifacts([pred_path, cm_path, cr_path, DATA_PATH])

    print(f"Eval done. accuracy={acc:.3f}, f1={f1:.3f}, precision={precision:.3f}, recall={recall:.3f}")
    print(f"Predictions saved -> {pred_path}")
    print(f"Confusion matrix  -> {cm_path}")
    print(f"Classif. report   -> {cr_path}")

if __name__ == "__main__":
    main()
