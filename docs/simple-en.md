# What we did at the AMD AI League (simply explained)

**As of 1 November 2026 · team kosi-it.** Deliberately written in plain language — a base for a blog
post or a quick explanation.

## What is this about?
The "AMD AI League" has six small tasks (mini-challenges). Each has a topic and a time window. You
build a program, pack it into a container (Docker image) and publish that container publicly. On
lablab.ai you submit the reference to it. AMD then runs the program automatically on an AMD GPU and
awards points.

The rules are the same every time: a specific base image (ROCm), at most 60 GB, a time limit per
question — and the answer has to be right.

## What did we build?
- **MC1 — onboarding:** courses, Discord, profile, ROCm certification. No code, but the foundation.
- **MC2 — text from images (OCR):** license plates, stop signs, speed limits, work-zone signs — also
  blurry, dark or with glare. Result as JSON.
- **MC3 — questions over a document pile (RAG):** PDF, Word, Excel, logs, code and images. Ten
  questions, each needing the exact value *and* the file it came from. When the answer is not in the
  files, the program says so instead of guessing.
- **MC4 — web research:** an agent that looks up a value on the web and names its source. Built, not
  yet submitted (see below).
- **MC5 — code repair:** an agent that finds a bug in a repository, proposes a patch and verifies it
  with tests.

## How does it work (roughly)?
- **A background service:** the AI model (Qwen2.5-VL-3B — understands text AND images) is loaded once
  and stays in memory. Every call is just a short message over a local socket. Otherwise the model
  would reload for every question and blow the time limit.
- **Finding & answering (MC3):** all files are cut into small text pieces. For each piece we compute a
  "fingerprint" (embedding). For a question we look up the most similar pieces and let the model form
  the answer — plus the source.
- **Images:** the model reads them directly.
- **Web (MC4):** the model gets excerpts of web pages and may only answer if the value appears
  verbatim on the page.
- **Code (MC5):** scanner → analyst → fixer → verifier. The verifier applies the patch and runs
  `pytest`. No green test, no valid patch.

## What was difficult? (and how we solved it)
1. **The model read images wrongly** (outputs like "100000…"). Cause: too-new version of the model
   library. Fix: pinned a matching version (4.55.4).
2. **Crash on the GPU in the image part** — a known AMD/ROCm stumbling block. Fix: switch off one
   acceleration path → stable, and even faster.
3. **Too many sources in MC3.** The rules want the smallest possible source list. Fix: strict check
   plus a second pass that may only remove.
4. **Deliberate traps in the file set** (broken, encrypted, unreadable). Fix: read every file
   separately — one broken file never stops the whole thing.
5. **One borderline case wobbled** — an answer sometimes stayed empty even though the information was
   there. Fix: a second attempt with a different prompt plus a rule-based fallback that answers only
   on an unambiguous hit.
6. **Broken patches (MC5).** The model miscounts lines in a diff. Fix: our own converter that ignores
   line numbers and searches for the text. Rate: 2 of 5 → 4 of 5.
7. **Docker repositories are private by default.** Our first submission snapshot could not be pulled
   by the grader. Since then: test anonymously after every push, only then submit.

## How did we test it?
- **MC2:** 10 official sample images → **10 out of 10 correct**.
- **MC3:** 10 official sample questions → **200 out of 200 points** (all correct, no citation errors).
- **MC5:** 5 self-built bug repositories → **4 of 5 repaired**, every patch confirmed by tests.
- **MC4:** search layer checked without the model (6 of 9 tasks return the right source) — the full
  test is still missing.
- Tested on real AMD GPU notebooks in the cloud (3 hours per day).

## And what about the points?
MC2 and MC3 are submitted and both images are publicly pullable — yet we do **not** appear in the
results list. Other teams reported the same. lablab and AMD say they are working on it. For MC4 there
is still **no task description and no input field** in the form — so the agent is finished but parked.

## Why are we doing this?
Hands-on experience with AMD GPUs (ROCm) and AI models — and the insight that in challenges like this
the **packaging** decides the score, not the model. And: it is fun to build something that really
works in a short time.
