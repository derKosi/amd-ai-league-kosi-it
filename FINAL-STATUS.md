# AMD AI League 2026 — what we built and how it went

Team **kosi-it** (solo). Six mini-challenges, September–December 2026, each a container on the
mandated ROCm base image.

## What we shipped

| Match | Artefact | Test result |
|---|---|---|
| MC1 Onboarding | — | completed (courses, Discord, ROCm certification) |
| MC2 OCR | container image (public registry, reference filed in the submission form) | 10/10 on the official sample images |
| MC3 RAG | container image (public registry, reference filed in the submission form) | 200/200 on the official sample questions |
| MC4 Web retrieval | code in `mc4/`, image built on the mandated base, reference filed | retrieval 6/9 without the model |
| MC5 Code repair | code in `mc5/` | 4/5 synthetic bugs fixed, each verified by `pytest` |

## The honest part

1. **MC2 and MC3 were submitted on 12 Oct 2026 and never graded.** Both mini-challenge fields were
   filled, neither submission was a draft, both images were public and pullable without credentials
   (verified anonymously; registry returns HTTP 200). We never appeared in the results list — not
   even as "Grading…" or "Failed". At least one other team (ChipQC Guardian) reported the identical
   pattern. Probable cause on our side: Docker Hub creates repositories private by default, and our
   scoring snapshot was taken before the images were public.
2. **Match 4 was never specified.** No brief, no starter kit, no contract — confirmed by lablab and
   AMD staff in Discord ("still waiting for details by AMD", "the deadline will be revised"). Public
   entries for that match openly state they had to assume the grader contract. We built against the
   MC3-shaped contract the others assumed, and parked it.
3. **Match 4 was submitted on the very last day.** The submission form finally gained a
   `Mini Challenge 4 Image` field on 1 December (deadline 20:00) — the event had meanwhile reappeared
   on a new domain (`lablab.build`). We filed the image reference in time; the image itself was built
   from the mandated ROCm base directly afterwards and pushed to the same tag, so it resolves at
   grading time. Because no brief was ever published, the contract is the one public entries assumed.
4. **The platform migrated mid-league.** lablab.ai became Starfield Labs; the event disappeared from
   the site and the Discord channels were removed. The league finally reappeared on a new domain
   (lablab.build) with Match 4 as the "final match" and a 1 December deadline — by then there was no
   time left to build and push a fresh 25 GB ROCm image from scratch (the local base image had been
   pruned).
5. **Two real engineering bugs**, documented in the blog post: a MIOpen conv3d crash in the vision
   tower (fixed by disabling the MIOpen conv path) and a transformers version that silently corrupted
   image answers (pinned to 4.55.4).

## What is in this repository

- `mc2/` — OCR pipeline (daemon + thin client, strict output normalisation)
- `mc3/` — retrieval pipeline (defensive parsing, necessity filter, citation audit)
- `mc4/` — web retrieval agent (keyless providers: PyPI, npm, GitHub releases, endoflife.date;
  cite-or-refuse verification)
- `mc5/` — four-stage code repair agent (scanner → analyst → fixer → verifier, patch applied and
  tested in a copy)
- `docs/` — blog post (German and English), simple explanations of both, promo one-pager

## Licence note

Containers built from this code include **Qwen2.5-VL-3B-Instruct** (Qwen Research License,
© Alibaba Cloud, "Built with Qwen", research/evaluation only) and **BAAI/bge-base-en-v1.5** (MIT).
See `NOTICE`.
