# -*- coding: utf-8 -*-
"""
Created on Thu Nov  6 22:11:28 2025

@author: berat
"""

import pytest
import numpy as np

class _FakeModel:
    """Hafif ve deterministik encode: her metni sabit boy (8) vektöre gömer."""
    def encode(self, texts, convert_to_numpy=True):
        if isinstance(texts, str):
            texts = [texts]
        out = []
        for t in texts:
            s = sum(ord(c) for c in t)
            L = len(t)
            vec = np.array([s, L, s % 7, L % 5, s % 11, L % 13, (s+L) % 17, (s*L) % 19], dtype=np.float32)
            out.append(vec)
        return np.stack(out, axis=0)

@pytest.fixture(autouse=True)
def patch_get_model(monkeypatch):
    # src.services.messi_service._get_model → FakeModel
    from src.services import messi_service
    monkeypatch.setattr(messi_service, "_get_model", lambda: _FakeModel())
    yield
    