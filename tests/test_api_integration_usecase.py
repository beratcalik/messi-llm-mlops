# -*- coding: utf-8 -*-
"""
Created on Thu Nov  6 22:12:36 2025

@author: berat
"""

from src.api.app import create_app
from src.services.messi_service import MessiService
from src.repositories.index_repo import IndexRepository
from src.domain.types import RetrievedDoc

class FakeRepo(IndexRepository):
    def search(self, query: str, top_k: int = 5):
        text = "Soru: Messi 2012'de kaç gol attı?\nCevap: 91\nKaynak: seed"
        return [RetrievedDoc(id="1", score=0.99, text=text)]

def test_post_ask_returns_answer_and_sources():
    app = create_app()
    app.testing = True

    # Gerçek FAISS yerine test servisini enjekte et
    app.messi_service = MessiService(repo=FakeRepo(), llm=None)

    with app.test_client() as c:
        r = c.post("/ask", json={"question": "Messi 2012'de kaç gol attı?", "top_k": 3})
        assert r.status_code == 200
        data = r.get_json()
        assert data["answer"].startswith("91")
        assert isinstance(data["sources"], list) and len(data["sources"]) >= 1

def test_post_ask_validation_error_when_empty():
    app = create_app()
    app.testing = True
    with app.test_client() as c:
        r = c.post("/ask", json={"question": ""})
        assert r.status_code == 400
        assert "question is required" in r.get_json()["error"].lower()
