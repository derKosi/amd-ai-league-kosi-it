---
title: "AMD AI League: RAG, OCR und die Kunst, einen Container zu verpacken"
date: 2026-11-01 12:00:00 +0100
categories: [Wettbewerbe, AI Agents]
tags: [amd, rocm, rag, ocr, docker, hackathon]
# image: /assets/img/posts/amd-ai-league.png   # Vorschaubild, falls vorhanden
---

Sechs Mini-Challenges zwischen September und Dezember, alle im selben Korsett: ein Container auf
dem vorgeschriebenen ROCm-Image, der offline laufen muss. Wir haben drei davon bearbeitet und
dabei mehr über Verpackung gelernt als über Modelle.

## Was gebaut wurde

**Match 1 — Onboarding.** Kurse, Discord, Profil, ROCm-Zertifizierung. Klingt nach Pflichtprogramm,
ist aber der Teil, der einem später die Abkürzungen erklärt (VRAM-Grenzen, Layer-Identität, Quota).

**Match 2 — OCR unter schlechten Bedingungen.** Kennzeichen, Stoppschilder, Tempolimits,
Baustellenschilder, teils verwackelt, dunkel oder mit Spiegelung. Ein Aufruf pro Bild:
`python3 /app/app.py --input-image /app/input/image_01.png`, Antwort als JSON daneben.

**Match 3 — Retrieval über einen feindlichen Dokumentenstapel.** PDFs, Word, Excel, Logs, Code und
Bilder, dazwischen drei absichtliche Fallen: eine unlesbare Datei, ein verschlüsseltes PDF, ein
unbekanntes Format. Zehn Fragen, zu jeder der exakte Wert *und* die minimale Quelldatei. Zwei
Invocationen: einmal `--index`, danach pro Frage ein neuer Prozess mit `--query-id` und `--query`.

Beides läuft über denselben Trick: ein Daemon lädt Qwen2.5-VL-3B und ein Embedding-Modell einmal
und bleibt im Speicher; jeder Aufruf ist ein dünner Client über einen Unix-Socket. Ohne das würde
das Modell bei jeder Frage neu laden und das 30-Sekunden-Budget sprengen.

## Die ehrlichen Fehler

1. **Ein Absturz, der nach allem anderen aussah.** Der Vision-Teil von Qwen2.5-VL stürzte auf der
   MI300X hart ab — bf16-Faltung über den MIOpen-Pfad. Lösung: `torch.backends.cudnn.enabled = False`.
   Danach stabil und sogar schneller. Solche Fehler findet man nicht durch Lesen, nur durch Laufen.

2. **Eine Bibliotheksversion, die Bilder still verfälschte.** Mit transformers 5.x las das Modell
   Kennzeichen als „100000…" — keine Exception, nur Unsinn. Mit 4.55.4 war dieselbe Datei korrekt.
   Seitdem ist die Version gepinnt, und ein Assert prüft nach jedem Build, dass torch noch der
   ROCm-Build ist (pip ersetzt ihn sonst gerne durch CUDA).

3. **Zitate sind teurer als Antworten.** Verlangt war die *minimale* Quellenliste. Unser erster Lauf
   antwortete richtig und bekam null Punkte, weil eine Datei zu viel zitiert war. Jetzt filtert eine
   Notwendigkeitsprüfung, danach darf ein zweiter Durchgang nur noch streichen — nie ergänzen.

4. **Der eigene Erfolg, der zum Problem wurde.** Docker Hub legt neue Repositories privat an. Unser
   erster Einreichungs-Snapshot entstand, als die Images noch nicht öffentlich waren — der Bewerter
   konnte sie nicht ziehen. Ergebnis: kein Eintrag in der Ergebnisliste, auch Wochen später nicht.
   Seitdem gilt: nach jedem Push anonym prüfen (`registry manifest` → HTTP 200), erst dann einreichen.

5. **Ein Wettbewerb ohne Spezifikation.** Für Match 4 (Web-Retrieval) existiert bis heute kein Brief,
   kein Starter-Kit und kein Feld im Formular. Bestätigt von lablab und AMD im Discord; die Frist
   wurde „under revision" gestellt. Wir haben den Agenten gegen den aus öffentlichen Projekten
   abgeleiteten Contract gebaut — und wieder geparkt.

## Kleine Modelle brauchen Struktur, keine Freiheit

Für Match 5 (Code-Reparatur) habe ich einen Vier-Stufen-Agenten gebaut: Scanner → Analyst →
Fixer → Verifier. Der Fixer darf nur einen Patch vorschlagen; der Verifier wendet ihn in einer
Kopie an und lässt `pytest` laufen.

Erster Benchmark: **2 von 5** Bugs gefixt. Die Fehlschläge waren keine Denkfehler, sondern
**kaputte Hunk-Header** — das Modell zählt Zeilen falsch. Ein eigener Diff-zu-Edit-Konverter, der
die Zeilennummern ignoriert und stattdessen Kontextzeilen im Original sucht, hob die Quote auf
**4 von 5**. Dazu kam ein whitespace-toleranter Matcher, weil das Modell Einrückungen „aufhübscht".

Die Lehre: Ein 3B-Modell ignoriert JSON-Anweisungen und liefert weiter Unified Diffs. Man muss seine
Ausgabe reparieren, nicht seine Anweisungen wiederholen. Ein leeres Ergebnis kostet weniger als ein
falsches — deshalb ist die Verifikation Pflicht, nicht Kür.

## Was ich beim nächsten Mal anders mache

- **Früher anonym pullen.** Der Check „kann ein Fremder das Image ziehen?" gehört vor die Einreichung,
  nicht danach.
- **Weniger Produkt-Story, mehr Spec.** Bewertet wird das Artefakt über die Mini-Challenge-Felder;
  die Beschreibung ist Beiwerk.
- **Verifikation von Anfang an.** Bei jedem Match gab es eine billige Prüfung (Tests, wörtlicher
  Beleg, Alias-Liste) — sie hat jedes Mal mehr gebracht als ein größeres Modell.

Code: [github.com/derKosi/amd-ai-league-kosi-it](https://github.com/derKosi/amd-ai-league-kosi-it)

*Gebaut mit AMD ROCm, PyTorch, Qwen2.5-VL-3B und bge-base. Danke an lablab und AMD für die
Infrastruktur — und für die Geduld bei den Nachfragen.*
