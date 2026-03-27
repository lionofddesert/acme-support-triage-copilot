from __future__ import annotations

import logging

import pandas as pd

from src.config import get_settings, setup_logging
from src.ml.model import TriageModel

logger = logging.getLogger(__name__)


def predict(settings=None):
    settings = settings or get_settings()
    setup_logging(settings.log_level)

    model = TriageModel(settings.artifacts_dir)
    df = pd.read_csv(settings.test_csv)

    results = []
    for _, row in df.iterrows():
        r = model.predict(row["subject"], row["body"])
        results.append(
            {
                "ticket_id": row["ticket_id"],
                "predicted_category": r.category,
                "predicted_priority": r.priority,
                "category_confidence": r.category_confidence,
                "priority_confidence": r.priority_confidence,
            }
        )

    out = pd.DataFrame(results)
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = settings.reports_dir / "test_predictions.csv"
    out.to_csv(out_path, index=False)
    logger.info("Predictions written to %s (%d rows)", out_path, len(out))
    return out


if __name__ == "__main__":
    predict()
