# AMD AI League — kosi-it

**Outcome, retrospektive und alle Zahlen: [FINAL-STATUS.md](FINAL-STATUS.md)** · Blog: [DE](docs/blog-de.md) / [EN](docs/blog-en.md) · One-Pager: [docs/promo-site.html](docs/promo-site.html)

Solutions for the [AMD AI League](https://lablab.ai/ai-hackathons/amd-lablab-ai-academy-challenge) hackathon: two containerized AI pipelines running on AMD GPUs with ROCm.

## mc3/ — Retrieval-Augmented Generation
Answers questions over a mixed-document corpus (PDF, DOCX, XLSX, CSV, logs, source code and images) with **minimal citation sets** and honest refusals for unanswerable questions.
- Retrieval: `BAAI/bge-base-en-v1.5` embeddings with identifier-aware scoring
- Answers: `Qwen2.5-VL-3B-Instruct` (single model for text and image questions)
- Defensive per-file parsing (broken/encrypted/unknown files never stop the walk), necessity filter + citation audit (only shrinks), deterministic fallbacks
- Runs as a resident daemon (models load once) behind a unix socket; per-query calls are thin clients

## mc4/ — Web information retrieval (Intelligent Web Retrieval)
An agent that answers a natural-language question with **one exact value plus the source URL**.
No brief was ever published for this match, so the contract is the one the other public entries
assume (same shape as MC3).
- resident daemon + thin `/app/app.py` client (30 s per query)
- keyless retrieval: short keyword query **and** the raw question, relevance filter
- direct providers for precise values: PyPI, npm, GitHub releases, endoflife.date
- cite-or-refuse: an answer is only returned if the value appears literally on the cited page

## mc5/ — Code repository repair
A four-stage agent: **Scanner → Analyst → Fixer → Verifier**.
- the fixer returns a unified diff (or JSON edits); a converter repairs wrong hunk headers by
  matching context lines instead of line numbers
- the verifier applies the patch in a copy and runs `pytest` / `npm test` / `compileall`
- benchmark on 5 synthetic bug repos: **4 of 5** fixed, every patch confirmed by tests

## mc2/ — OCR
Transcribes license plates, stop signs, speed limits, plaques and multi-line work-zone signs under adverse conditions (blur, glare, low light), normalized to the challenge rules.

## How it runs
Both containers build `FROM rocm/pytorch` (the AMD-mandated base image) and bake the model weights in at build time — evaluation runs offline.
- MC3 contract: `python3 app.py --index <corpus>` then `python3 app.py --query-id <id> --query "<text>"`
- MC2 contract: `python3 app.py --input-image <path>` → JSON with `text`/`confidence`

## Notes
- Challenge sample data (corpus, images, questions) is **not** redistributed here — grab it from the official AMD challenge kit.
- In our evaluation run the MC2 weights layer was deduplicated by copying from the MC3 image; the Dockerfile here downloads the weights directly (same contents).
- Development note: built with AI assistance (AutoClaw); all runtime inference is local on AMD GPUs with open models.
- We also completed Match 1 (onboarding + ROCm certification).

## Third-party components
See [NOTICE](NOTICE). Qwen2.5-VL-3B-Instruct (Qwen Research License, © Alibaba Cloud — research/evaluation use) and BAAI/bge-base-en-v1.5 (MIT).

---
Team kosi-it · Mathias Kosinski · AMD AI League 2026
