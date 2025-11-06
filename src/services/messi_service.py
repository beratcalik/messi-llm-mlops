# src/services/messi_service.py
from typing import List, Optional
from ..domain.types import QAQuery, QAAnswer, RetrievedDoc
from ..repositories.index_repo import IndexRepository

try:
    from ..utils_mlflow import start_run
except Exception:
    from contextlib import contextmanager
    @contextmanager
    def start_run(*args, **kwargs):
        yield

import re
import numpy as np
from ..rag_query import _get_model  # all-MiniLM-L6-v2 model cache

QA_Q_RE = re.compile(r"^\s*Soru:\s*(.*)", re.IGNORECASE | re.MULTILINE)
QA_A_RE = re.compile(r"^\s*Cevap:\s*(.*)", re.IGNORECASE | re.MULTILINE)

# Eşikler
SIM_THRESHOLD = 0.60

_WORD_RE = re.compile(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9]+")

def _keywords(s: str) -> set[str]:
    toks = [t.lower() for t in _WORD_RE.findall(s)]
    return {t for t in toks if len(t) >= 3}

def _has_overlap(a: str, b: str) -> bool:
    return len(_keywords(a) & _keywords(b)) > 0

def parse_qa_block(text: str) -> tuple[Optional[str], Optional[str]]:
    q = QA_Q_RE.search(text)
    a = QA_A_RE.search(text)
    return (q.group(1).strip() if q else None, a.group(1).strip() if a else None)

def pick_best_answer(user_question: str, docs: List[RetrievedDoc]) -> Optional[str]:
    if not docs:
        return None

    model = _get_model()
    parsed = [parse_qa_block(d.text) for d in docs]
    cand_questions = [pq for (pq, pa) in parsed if pq]
    if not cand_questions:
        return None

    q_vec = model.encode([user_question], convert_to_numpy=True)
    c_vecs = model.encode(cand_questions, convert_to_numpy=True)
    # cosine
    q_vec = q_vec / (np.linalg.norm(q_vec, axis=1, keepdims=True) + 1e-12)
    c_vecs = c_vecs / (np.linalg.norm(c_vecs, axis=1, keepdims=True) + 1e-12)
    sims = (q_vec @ c_vecs.T)[0]

    best_idx = int(np.argmax(sims))
    best_sim = float(sims[best_idx])
    best_cand_q = cand_questions[best_idx]

    # Hem benzerlik hem de en az 1 ortak anahtar-kelime şartı
    if best_sim < SIM_THRESHOLD or not _has_overlap(user_question, best_cand_q):
        return None

    # parsed indeksine map’le
    counter = -1
    for i, (pq, pa) in enumerate(parsed):
        if pq:
            counter += 1
            if counter == best_idx:
                return pa
    return None

# (Opsiyonel) bilinen gerçekler
FACTS = {
    "messi 2012'de kaç gol": "91 (yıl içi toplam; kulüp + Arjantin)",
    "messi 2012 gol": "91 (yıl içi toplam; kulüp + Arjantin)",
}
def lookup_fact(q: str) -> Optional[str]:
    key = q.lower()
    for k, v in FACTS.items():
        if k in key:
            return v
    return None

class MessiService:
    def __init__(self, repo: IndexRepository, llm: Optional[object] = None):
        self.repo = repo
        self.llm = llm

    def build_prompt(self, question: str, docs: List[RetrievedDoc]) -> str:
        context = "\n\n---\n\n".join(d.text for d in docs)
        system = (
            "You are an expert assistant about Lionel Messi. "
            "Answer concisely in Turkish when the question is Turkish. "
            "Ground answers ONLY in the provided context; if unsure, say you don't know."
        )
        return f"{system}\n\nKontekst:\n{context}\n\nSoru: {question}\nCevap:"

    def answer(self, q: QAQuery, top_k: int = 5) -> QAAnswer:
        # Not: QAQuery zaten pydantic ile kısa stringleri reddediyor (min length)
        with start_run(experiment_name="messi-llm", run_name="inference"):
            # 1) İndeksten Top-K getir
            docs = self.repo.search(q.question, top_k=top_k)

            # 2) LLM yoksa: önce QA blokları ile dene
            if self.llm is None:
                best = pick_best_answer(q.question, docs)
                if best:
                    return QAAnswer(answer=best, sources=docs)

                # 3) Cevap bulunamadıysa, (opsiyonel) FACTS kısayolu
                fact = lookup_fact(q.question)
                if fact:
                    return QAAnswer(answer=fact, sources=docs)

                # 4) Hâlâ yoksa net mesaj
                return QAAnswer(
                    answer="Bu soruya korpusta güvenilir bir yanıt bulamadım.",
                    sources=docs
                )

            # LLM varsa: RAG promptu ile üret
            prompt = self.build_prompt(q.question, docs)
            text = self.llm.generate(prompt)
            return QAAnswer(answer=text, sources=docs)
