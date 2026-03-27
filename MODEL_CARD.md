# Model Card: AcmeDesk Triage Classifier

## Model Details

- **Type:** TF-IDF + LogisticRegression (two separate models)
- **Framework:** scikit-learn
- **Features:** Combined `subject body` text
- **Vectorizer:** TF-IDF with bigrams, 8,000 max features, sublinear TF, English stop words removed
- **Training data:** 280 synthetic support tickets

## Intended Use

Automatic triage of incoming support tickets into:
- **Category** (9 classes): Billing & Payments, Authentication & Access, Integrations & API, Data Export & Reporting, Performance & Reliability, Security & Compliance, Account & Subscription, Bugs & Errors, Feature Request
- **Priority** (3 levels): P0 (critical), P1 (high impact), P2 (normal)

## Performance

Evaluated via stratified 5-fold cross-validation on the training set.

### Category Classification
- **Macro F1:** 1.0

### Priority Classification
- **Macro F1:** 0.77
- **Weighted F1:** 0.70
- **P0 Recall:** 1.0 (all critical tickets correctly identified)
- **P1 Recall:** 0.61
- **P2 Recall:** 0.71

## Assumptions

1. Ticket text (subject + body) contains sufficient signal for classification
2. The 9 category labels are mutually exclusive
3. Priority definitions (P0/P1/P2) are consistent and well-defined

## Limitations

1. **Small training set (280 samples):** Performance may degrade on out-of-distribution tickets. The perfect category F1 is likely due to the synthetic nature of the data.
2. **Synthetic data:** The training data is synthetic and may not reflect the ambiguity and noise of real support tickets.
3. **P1 recall is lowest (0.61):** The model struggles most with P1 tickets, likely because P1 overlaps with both P0 (high urgency) and P2 (normal) characteristics. The majority of errors (85/280 = 30.4%) are P1↔P2 confusions, which is expected given the subtle distinction between high-impact and normal priority.
4. **No temporal awareness:** The model treats all text equally and cannot detect urgency from timestamps or escalation patterns.
5. **English only:** No multilingual support.

## Risks and Failure Modes

1. **Misclassified P0 as P2:** A critical outage could be deprioritized. Mitigated by high P0 recall (1.0), but may not hold on real data.
2. **Category overlap:** Tickets about "billing for API usage" could be classified as either Billing or Integrations. The model picks one; the RAG pipeline compensates by also searching related categories on low confidence.
3. **Adversarial input:** Deliberately crafted tickets could manipulate classification. The ML model is relatively robust to this since TF-IDF doesn't follow instructions, but edge cases exist.
4. **Concept drift:** As product features change, new ticket patterns may emerge that don't fit existing categories.

## Ethical Considerations

- The model is used for triage assistance, not final decisions. Human agents review all critical (P0) tickets.
- No personal data is used as features — only ticket subject and body text.
- Confidence scores are exposed to enable human-in-the-loop review for uncertain predictions.
