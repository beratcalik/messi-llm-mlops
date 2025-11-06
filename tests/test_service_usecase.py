# -*- coding: utf-8 -*-
"""
Created on Thu Nov  6 22:12:06 2025

@author: berat
"""

import pytest
from pydantic import ValidationError

from src.services.messi_service import MessiService
from src.domain.types import QAQuery, RetrievedDoc
from src.repositories.index_repo import IndexRepository

class FakeRepo(IndexRepository):
    def __init__(self, docs): self.docs = docs
    def search(self, query: str, top_k: int = 5):
        return self.docs[:top_k]

def doc(q, a, src="seed"):
    text = f"Soru: {q}\nCevap: {a}\nKaynak: {src}"
    return RetrievedDoc(id="x", score=0.99, text=text)

def test_answer_happy_path_best_match():
    repo = FakeRepo([
        doc("Messi'nin pozisyonu nedir?", "Forvet"),
        doc("Messi 2012'de kaç gol attı?", "91"),
    ])
    svc = MessiService(repo=repo, llm=None)
    out = svc.answer(QAQuery(question="Messi 2012'de kaç gol attı?"))
    assert out.answer.startswith("91")
    assert len(out.sources) > 0

def test_answer_no_good_match_returns_not_found():
    repo = FakeRepo([doc("Alakasız bir şey", "X")])
    svc = MessiService(repo=repo, llm=None)
    out = svc.answer(QAQuery(question="Tamamen farklı soru"))
    assert "bulamadım" in out.answer.lower()

def test_answer_empty_question_guard():
    repo = FakeRepo([])
    svc = MessiService(repo=repo, llm=None)
    # Pydantic, boş stringte ValidationError fırlatır; servise ulaşmadan patlar
    with pytest.raises(ValidationError):
        svc.answer(QAQuery(question=""))
