# MC4 — Einreichung (Stand 1.12.2026, 19:50)

**Feld:** `mini_challenge_4_image` auf
`https://lablab.build/ai-hackathons/amd-lablab-ai-academy-challenge/kosi-it/submission`
(Step 1, unter MC2/MC3).

**Deadline:** 1. Dezember 2026, 20:00 (Ortszeit). MC4 ist laut Seite der „Final Match".

**Blocker am 1.12.:** Kein offizieller Brief/Kit (nur `mc3-starter-kit.zip` verlinkt) **und** das
ROCm-Basis-Image war lokal nicht vorhanden (Docker-VM zurückgesetzt) → 20-GB-Pull, der nicht mehr
rechtzeitig fertig wurde.

**Sofort startklar, sobald Basis vorhanden:**
```bash
TARGET=<registry>/<user>/<repo>:<tag> ./build-and-push.sh   # baut und pusht (~45 Min inkl. Gewichte)
```
Danach nur noch the image reference (kept out of this repository — the rules forbid advertising it publicly) ins Feld eintragen und „Update Submission".

**Was der Agent kann** (Retrieval ohne Modell: 6/9, Modell-Antworten korrekt, Verifikation greift):
- Daemon + dünner `/app/app.py`-Client, 30-s-Budget pro Query
- Suche: Frage **und** kurze Keyword-Phrase, Relevanzfilter
- direkte Provider: PyPI, npm, GitHub Releases, endoflife.date
- cite-or-refuse: Antwort nur, wenn der Wert wörtlich auf der zitierten Seite steht
