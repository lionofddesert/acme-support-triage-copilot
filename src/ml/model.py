from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from src.ml.train import combine_text

logger = logging.getLogger(__name__)


@dataclass
class TriageResult:
    category: str
    priority: str
    category_confidence: float
    priority_confidence: float


class TriageModel:
    def __init__(self, artifacts_dir: Path):
        self.vectorizer = joblib.load(artifacts_dir / "tfidf_vectorizer.joblib")
        self.category_model = joblib.load(artifacts_dir / "category_model.joblib")
        self.priority_model = joblib.load(artifacts_dir / "priority_model.joblib")
        self.label_metadata = joblib.load(artifacts_dir / "label_metadata.joblib")
        logger.info("Triage model loaded from %s", artifacts_dir)

    def predict(self, subject: str, body: str) -> TriageResult:
        text = combine_text(subject, body)
        X = self.vectorizer.transform([text])

        cat_probs = self.category_model.predict_proba(X)[0]
        cat_idx = int(np.argmax(cat_probs))
        category = self.category_model.classes_[cat_idx]
        cat_conf = float(cat_probs[cat_idx])

        pri_probs = self.priority_model.predict_proba(X)[0]
        pri_idx = int(np.argmax(pri_probs))
        priority = self.priority_model.classes_[pri_idx]
        pri_conf = float(pri_probs[pri_idx])

        return TriageResult(
            category=category,
            priority=priority,
            category_confidence=round(cat_conf, 4),
            priority_confidence=round(pri_conf, 4),
        )
