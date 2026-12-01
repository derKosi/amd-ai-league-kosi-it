# Was wir bei der AMD AI League gemacht haben (einfach erklärt)

**Stand: 1. November 2026 · Team kosi-it.** Absichtlich einfach geschrieben — als Grundlage für einen Blogbeitrag oder eine kurze Erklärung.

## Worum geht es?
Bei der „AMD AI League" gibt es sechs kleine Aufgaben (Mini-Challenges). Jede Aufgabe hat ein Thema und ein Zeitfenster. Man baut ein Programm, packt es in einen Container (Docker-Image) und stellt den Container öffentlich bereit. Bei lablab.ai reicht man dann die Referenz darauf ein. AMD lässt das Programm anschließend automatisch auf einer AMD-GPU laufen und vergibt Punkte.

Die Regeln sind bei jeder Aufgabe gleich: ein bestimmtes Basis-Image (ROCm), höchstens 60 GB, ein Zeitlimit pro Frage — und die Antwort muss stimmen.

## Was haben wir gebaut?
- **MC1 — Onboarding:** Kurse, Discord, Profil, ROCm-Zertifizierung. Kein Code, aber die Grundlage.
- **MC2 — Text aus Bildern (OCR):** Kennzeichen, Stoppschilder, Tempolimits, Baustellenschilder — auch unscharf, dunkel oder mit Spiegelung. Ergebnis als JSON.
- **MC3 — Fragen über einen Dokumentenstapel (RAG):** PDF, Word, Excel, Logs, Code und Bilder. Zehn Fragen, zu jeder der genaue Wert *und* die Datei, aus der er stammt. Wenn die Antwort nicht in den Dateien steht, sagt das Programm das — statt zu raten.
- **MC4 — Web-Recherche:** Ein Agent, der im Netz nach einem Wert sucht und die Quelle nennt. Gebaut, aber noch nicht eingereicht (siehe unten).
- **MC5 — Code-Reparatur:** Ein Agent, der Fehler in einem Repository findet, einen Patch vorschlägt und ihn mit Tests prüft.

## Wie funktioniert es (grob)?
- **Ein Hintergrund-Dienst:** Das KI-Modell (Qwen2.5-VL-3B — versteht Text UND Bilder) wird einmal geladen und bleibt im Speicher. Jeder Aufruf ist nur ein kurzer Funkspruch über einen lokalen Kanal. Sonst müsste das große Modell bei jeder Frage neu laden — und das Zeitlimit würde reißen.
- **Finden & Antworten (MC3):** Alle Dateien werden in kleine Textstücke zerlegt. Für jedes Stück berechnen wir einen „Fingerabdruck" (Embedding). Bei einer Frage suchen wir die ähnlichsten Stücke und lassen das Modell daraus die Antwort bilden — plus die Quelle.
- **Bilder:** liest das Modell direkt.
- **Web (MC4):** Das Modell bekommt Ausschnitte von Webseiten und darf nur antworten, wenn der Wert wörtlich auf der Seite steht.
- **Code (MC5):** Scanner → Analyst → Fixer → Verifier. Der Verifier wendet den Patch an und lässt `pytest` laufen. Ohne grünen Test gilt der Patch nicht.

## Was war schwierig? (und wie wir es gelöst haben)
1. **Modell las Bilder falsch** (Ausgaben wie „100000…"). Ursache: zu neue Version der Modell-Bibliothek. Lösung: passende Version fest gepinnt (4.55.4).
2. **Absturz auf der GPU im Bild-Teil** — ein bekannter AMD/ROCm-Stolperstein. Lösung: einen Beschleunigungs-Pfad abschalten → stabil, sogar schneller.
3. **Zu viele Quellen bei MC3.** Verlangt ist die kleinstmögliche Quellenliste. Lösung: strenge Prüfung + ein zweiter Durchgang, der nur streichen darf.
4. **Absichtliche Fallen im Dateistapel** (kaputt, verschlüsselt, unlesbar). Lösung: jede Datei einzeln lesen — eine kaputte Datei stoppt nie das Ganze.
5. **Ein Grenzfall wackelte** — eine Antwort blieb manchmal leer, obwohl die Information im Text stand. Lösung: zweiter Versuch mit anderem Prompt + regelbasierter Fallback, der nur bei eindeutigem Treffer antwortet.
6. **Kaputte Patches (MC5).** Das Modell zählt Zeilen im Diff falsch. Lösung: eigener Umbau, der Zeilennummern ignoriert und den Text sucht. Quote: 2 von 5 → 4 von 5.
7. **Docker-Repositories sind standardmäßig privat.** Unser erster Einreichungs-Stand war für den Prüfer nicht abrufbar. Seitdem: nach jedem Upload anonym testen, dann erst einreichen.

## Wie haben wir getestet?
- **MC2:** 10 offizielle Beispielbilder → **10 von 10 richtig**.
- **MC3:** 10 offizielle Beispielfragen → **200 von 200 Punkten** (alle richtig, keine Zitat-Fehler).
- **MC5:** 5 selbstgebaute Bug-Repositories → **4 von 5 repariert**, jeder Patch durch Tests bestätigt.
- **MC4:** Suchschicht ohne Modell geprüft (6 von 9 Aufgaben liefern die richtige Quelle) — der volle Test fehlt noch.
- Getestet auf echten AMD-GPU-Notebooks in der Cloud (3 Std./Tag).

## Und was ist mit den Punkten?
MC2 und MC3 sind eingereicht und beide Images sind öffentlich abrufbar — trotzdem erscheinen wir **nicht** in der Ergebnisliste. Andere Teams haben dasselbe Problem gemeldet. lablab und AMD sagen, sie arbeiten daran. Für MC4 gibt es bis heute **keine Aufgabenbeschreibung und kein Eingabefeld** im Formular — deshalb ist der Agent fertig, aber geparkt.

## Warum machen wir das?
Praxiserfahrung mit AMD-GPUs (ROCm) und KI-Modellen — und die Erkenntnis, dass bei solchen Aufgaben die **Verpackung** über die Punkte entscheidet, nicht das Modell. Und: Es macht Spaß, in kurzer Zeit etwas zu bauen, das wirklich funktioniert.
