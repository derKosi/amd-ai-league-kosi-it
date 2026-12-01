---
title: "AMD AI League: RAG, OCR and the art of packaging a container"
date: 2026-11-01 12:00:00 +0100
categories: [Wettbewerbe, AI Agents]
tags: [amd, rocm, rag, ocr, docker, hackathon]
# image: /assets/img/posts/amd-ai-league.png
---

Six mini-challenges between September and December, all in the same corset: one container on the
mandated ROCm base image, running offline. We worked on three of them and learned more about
packaging than about models.

## What we built

**Match 1 — onboarding.** Courses, Discord, profile, ROCm certification. Sounds like box-ticking,
but it is the part that later explains the ground rules (VRAM limits, layer identity, daily quota).

**Match 2 — OCR under bad conditions.** License plates, stop signs, speed limits, work-zone signs,
some blurred, dark or with glare. One call per image:
`python3 /app/app.py --input-image /app/input/image_01.png`, answer as JSON next to it.

**Match 3 — retrieval over a hostile document pile.** PDFs, Word, Excel, logs, code and images, plus
three deliberate traps: an unreadable file, an encrypted PDF, an unknown format. Ten questions, each
needing the exact value *and* the minimal source file. Two invocations: `--index` once, then a new
process per question with `--query-id` and `--query`.

Both run on the same trick: a daemon loads Qwen2.5-VL-3B and an embedding model once and keeps them
in memory; every call is a thin client over a unix socket. Without that, the model would reload for
every question and blow the 30-second budget.

## The honest mistakes

1. **A crash that looked like everything else.** Qwen2.5-VL's vision tower died hard on the MI300X —
   bf16 convolution through the MIOpen path. Fix: `torch.backends.cudnn.enabled = False`. Stable
   afterwards, and faster. You do not find these by reading code, only by running it.

2. **A library version that silently corrupted images.** With transformers 5.x the model read plates
   as "100000…" — no exception, just nonsense. With 4.55.4 the same file was correct. Since then the
   version is pinned, and an assert after every build checks that torch is still the ROCm build
   (pip happily swaps in CUDA).

3. **Citations cost more than answers.** The task asked for the *minimal* source list. Our first run
   answered correctly and still scored zero because one file too many was cited. Now a necessity
   filter runs first, and a second pass may only remove citations — never add.

4. **Our own success turned into a problem.** Docker Hub creates new repositories as private. Our
   first submission snapshot was taken while the images were not yet public — the grader could not
   pull them. Result: no entry in the results list, weeks later still. Since then: after every push,
   verify anonymously (`registry manifest` → HTTP 200), only then submit.

5. **A competition without a specification.** For Match 4 (web retrieval) there is still no brief, no
   starter kit and no field in the submission form. Confirmed by lablab and AMD in Discord; the
   deadline was put "under revision". We built the agent against the contract derived from public
   entries — and parked it again.

## Small models need structure, not freedom

For Match 5 (code repair) I built a four-stage agent: scanner → analyst → fixer → verifier. The fixer
may only propose a patch; the verifier applies it to a copy and runs `pytest`.

First benchmark: **2 of 5** bugs fixed. The failures were not reasoning errors but **broken hunk
headers** — the model miscounts lines. A custom diff-to-edit converter that ignores line numbers and
searches for context lines instead raised it to **4 of 5**. A whitespace-tolerant matcher was added on
top, because the model likes to "tidy" indentation.

The lesson: a 3B model ignores JSON instructions and keeps emitting unified diffs. You repair its
output, not repeat your instructions. An empty result costs less than a wrong one — so verification
is mandatory, not decoration.

## What I will do differently

- **Pull anonymously earlier.** The check "can a stranger pull this image?" belongs before the
  submission, not after it.
- **Less product story, more spec.** What gets graded is the artefact behind the mini-challenge
  fields; the description is decoration.
- **Verification from day one.** Every match had a cheap check (tests, literal evidence, alias list) —
  and it paid off more than a bigger model ever would.

Code: [github.com/derKosi/amd-ai-league-kosi-it](https://github.com/derKosi/amd-ai-league-kosi-it)

*Built with AMD ROCm, PyTorch, Qwen2.5-VL-3B and bge-base. Thanks to lablab and AMD for the
infrastructure — and for their patience with the follow-up questions.*
