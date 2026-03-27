# Dataset Pack: AcmeDesk Support Triage + RAG

This dataset is **synthetic** and intended for hiring evaluation.

## Files
- `tickets_train.csv`: labeled training data for traditional ML
- `tickets_test.csv`: unlabeled tickets for inference
- `kb_docs/`: knowledge base documents used for RAG grounding
- `eval_questions.jsonl`: offline evaluation prompts with suggested expected docs

## tickets_train.csv schema
- `ticket_id` (string)
- `subject` (string)
- `body` (string)
- `category_label` (string; one of the categories below)
- `priority_label` (string; one of P0/P1/P2)

## Category labels
- Billing & Payments
- Authentication & Access
- Integrations & API
- Data Export & Reporting
- Performance & Reliability
- Security & Compliance
- Account & Subscription
- Bugs & Errors
- Feature Request

## Priority labels
- **P0**: critical outage, widespread access issues, security incidents
- **P1**: high impact but not total outage (billing/payment errors, repeated 500s, rate limit issues)
- **P2**: normal support requests and feature requests

## Notes
- The KB docs are short markdown files designed to support grounded answers with citations.
- You may optionally re-chunk docs, add metadata, or restructure retrieval.
