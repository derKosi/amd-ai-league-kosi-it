# Abschluss — AMD AI League 2026 (Team kosi-it)

**Stand: 1. Dezember 2026**

## Eingereicht
| Match | Artefakt | Nachweis |
|---|---|---|
| MC2 OCR | Container-Image, Referenz im Formular | 10/10 auf den offiziellen Beispielbildern |
| MC3 RAG | Container-Image, Referenz im Formular | 200/200 auf den offiziellen Beispielfragen |
| MC4 Web | Container-Image auf der Pflicht-Basis, Referenz im Formular | Retrieval 6/9 (ohne Modell), cite-or-refuse |
| MC1 | Onboarding, Kurse, ROCm-Zertifizierung | abgeschlossen |

Alle drei Referenzen stehen im Submission-Formular auf `lablab.build`
(Team `kosi-it`), zuletzt gespeichert am **1.12.2026, 20:00**.

## Was nicht geklappt hat
- **Kein Grading für MC2/MC3**: Felder gefüllt, Images öffentlich und anonym pullbar, kein Draft,
  nicht disqualifiziert — trotzdem nie in der Ergebnisliste. Mindestens ein weiteres Team
  (ChipQC Guardian) meldete dasselbe Muster.
- **MC4 ohne Spezifikation**: kein Brief, kein Starter-Kit, kein Contract — bestätigt von lablab/AMD
  im Discord. Gebaut wurde gegen den aus öffentlichen Beiträgen abgeleiteten Contract.
- **Plattform-Migration mitten in der Liga**: lablab.ai → Starfield Labs → lablab.build; Discord-Kanäle
  gelöscht, Ergebnisse nicht mehr einsehbar.

## Aufgeräumt
- Repo öffentlich, **ohne** Image-Referenzen (Regel) und **ohne** Credentials/Keys.
- `docs/`: Blog DE/EN, einfache Erklärungen DE/EN, Promo-Onepager.
- `FINAL-STATUS.md`: vollständige, ehrliche Rückschau mit Zahlen.
- `mc4/SUBMISSION.md`: Einreichungsweg + Build-Anleitung (`TARGET=… ./build-and-push.sh`).
