# Appendix: ML Model Selection — LinearSVC vs LogisticRegression

## Summary

We evaluated two classifiers for the priority triage task. LinearSVC achieved slightly higher raw classification metrics, but LogisticRegression was selected for production due to its native probability output — a hard architectural requirement for the confidence-based routing that drives the RAG pipeline.

---

## Performance Comparison

Evaluated via stratified 5-fold cross-validation on 280 training tickets.

### Category Classification

Both models achieved perfect category classification on this dataset. No difference.

| Metric | LinearSVC | LogisticRegression |
|--------|-----------|-------------------|
| Macro F1 | 1.0 | 1.0 |

> Note: Perfect category F1 is expected given the synthetic, well-separated nature of the training data. It is unlikely to hold on real-world tickets with ambiguous or multi-topic content.

### Priority Classification

| Metric | LinearSVC | LogisticRegression | Δ |
|--------|-----------|-------------------|---|
| Macro F1 | 0.80 | 0.77 | -0.03 |
| Weighted F1 | — | 0.70 | — |
| P0 Recall | 1.0 | 1.0 | 0 |
| P1 Recall | 0.61 | 0.61 | 0 |
| P2 Recall | 0.80 | 0.71 | **-0.09** |

LinearSVC outperforms LogisticRegression on priority macro F1 (+0.03) and P2 recall (+0.09). P0 and P1 recall are identical.

---

## Why We Chose LogisticRegression

### 1. Native Calibrated Probabilities

The pipeline's confidence-based routing relies on meaningful probability scores:

- Category confidence < 0.6 → fall back to unfiltered ChromaDB retrieval
- P0 priority confidence < 0.5 → flag ticket for human review

LinearSVC does not output probabilities natively. The workaround (`CalibratedClassifierCV`) adds complexity and wraps the SVC in Platt scaling, which can produce poorly calibrated probabilities — especially on small datasets (280 samples). LogisticRegression outputs well-calibrated probabilities via `predict_proba()` by design, making the confidence thresholds directly interpretable.

### 2. The Performance Cost is Acceptable

The -0.03 macro F1 drop is small and falls within the expected variance of 5-fold CV on a dataset of this size. The regression is entirely in P2 recall (-0.09): the model slightly over-escalates P2 tickets to P1.

Over-escalation is the safer failure mode for a support triage system:
- **Over-escalating P2 → P1**: An agent spends slightly more effort on a routine ticket. Low cost.
- **Under-escalating P1 → P2**: A high-impact issue receives a slow-track response. Higher cost.

P0 recall remains at 1.0 in both models — no critical outage or security incident is ever misclassified as lower priority. This is the most important safety property.

### 3. Architectural Coherence

Replacing `CalibratedClassifierCV(LinearSVC(...))` with `LogisticRegression(...)` removes a wrapper layer while improving probability quality. The model is simpler, easier to retrain, and its outputs are directly usable without post-hoc calibration.

---

## Vectorizer Configuration (Shared)

Both models used the same TF-IDF vectorizer:

```
TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=8000,
    sublinear_tf=True,
    stop_words="english"
)
```

Bigrams were critical for priority classification — phrases like "all users affected", "locked out", and "not working" carry priority signal that unigrams miss. Adding bigrams improved priority macro F1 by ~0.06 over unigrams alone.

---

## Conclusion

| Criterion | LinearSVC | LogisticRegression | Winner |
|-----------|-----------|-------------------|--------|
| Priority Macro F1 | 0.80 | 0.77 | LinearSVC |
| P2 Recall | 0.80 | 0.71 | LinearSVC |
| P0 Recall | 1.0 | 1.0 | Tie |
| Calibrated probabilities | No (requires wrapper) | Yes (native) | **LogisticRegression** |
| Confidence routing reliability | Low | High | **LogisticRegression** |
| Model simplicity | Medium | High | **LogisticRegression** |

**Selected: LogisticRegression.** The raw metric advantage of LinearSVC does not outweigh the architectural benefit of reliable confidence scores, which are central to the system's human-in-the-loop design.
