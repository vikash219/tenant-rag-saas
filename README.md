# Tenant RAG SaaS

[Free public retrieval demo](https://vikash219.github.io/tenant-rag-saas/)

A local multi-workspace RAG reference implementation: PBKDF2 password hashing, expiring hashed bearer sessions, one physically separate SQLite FTS5 index per account, document ingestion, deletion, tenant-scoped retrieval, optional CPU Qwen generation, and source excerpts. Public demo uses fictional workspaces and browser-local lexical retrieval; the authenticated backend and inference run locally.

## Run
```bash
pip install -r requirements.txt
# Optional actual local inference:
pip install -r requirements-llm.txt
export TENANT_RAG_MODEL=/path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf
uvicorn app:app --host 127.0.0.1 --port 8000
python -m unittest discover -s tests -v
```
Account sessions are held only in UI memory, and token hashes are persisted. Tenant identifiers are server-derived, never accepted as a query parameter. Uploaded PDFs must have text (no OCR). The tenant database separates FTS ranking corpora.

## Reproducible real-data benchmark
```bash
python benchmarks/run.py --model /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf
```
Official Stanford SQuAD 2.0 dev-v2.0 file checked by SHA-256, synthetic grouping of article titles into three tenants, 1,204 source passages. Fresh execution: 240 answerable retrieval questions, hit@1 77.92%, hit@5 92.50%; no foreign tenant passages in those retrievals. Actual local model evaluated on 24 retrieved answerable questions (29.17% exact match, 30.28% token F1) and 12 oracle-context unanswerable questions (33.33% abstention). These are small generation pilots, not production quality. A literal span can still be semantically incorrect, as the unanswerable test demonstrates. Four unit/API tests passed including isolation, delete authorization, invalid token/logout and tenant-local duplicate handling.

The demo is not an Internet-hosted SaaS service. Before real deployment add TLS, encrypted backups, rate limiting, tenant administration, verified email, password reset, session controls, security review, resource limits and stronger retrieval/generation quality. No customer data or secrets are shipped. SQuAD source is CC BY-SA 4.0, Rajpurkar, Jia and Liang (2018); source data downloaded at evaluation time, no document content included in result rows.
