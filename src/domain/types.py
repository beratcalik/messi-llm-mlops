# -*- coding: utf-8 -*-
"""
Created on Thu Nov  6 20:29:16 2025

@author: berat
"""

# src/domain/types.py
from pydantic import BaseModel, Field
from typing import List

class QAQuery(BaseModel):
    """Kullanıcıdan gelen soru."""
    question: str = Field(min_length=2, description="Kullanıcı sorusu")

class RetrievedDoc(BaseModel):
    """İndeksten dönen bir belge/satır."""
    id: str
    score: float
    text: str

class QAAnswer(BaseModel):
    """Sonuç: Cevap + kaynaklar."""
    answer: str
    sources: List[RetrievedDoc] = []
