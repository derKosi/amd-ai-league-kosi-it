#!/usr/bin/env python3
"""
Erzeugt synthetische Testbilder für lokale Smoke-Tests des OCR-Containers.

Hinweis: Die offiziellen Beispielbilder aus dem Briefing sind nur im PDF
illustriert (nicht einzeln herunterladbar) — diese Bilder hier dienen nur dem
Plumbing-Test (Formate + Contract), nicht dem Modell-Tuning.
"""
from __future__ import annotations

import os

from PIL import Image, ImageDraw, ImageFont

OUT = os.path.join(os.path.dirname(__file__), "..", "samples")

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
]


def font(size: int):
    for path in FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def plate(path: str, text: str, fmt: str | None = None, angle: float = 0.0) -> None:
    img = Image.new("RGB", (900, 420), "#f2f0ea")
    d = ImageDraw.Draw(img)
    d.rectangle([30, 30, 870, 390], outline="#222222", width=6)
    d.text((70, 140), text, font=font(120), fill="#111111")
    if angle:
        img = img.rotate(angle, expand=True, fillcolor="#f2f0ea")
    img.save(path, format=fmt)


def sign(path: str, lines: list[str], fmt: str | None = None, fill: str = "#111111") -> None:
    img = Image.new("RGB", (900, 700), "#ffffff")
    d = ImageDraw.Draw(img)
    y = 120
    for line in lines:
        d.text((80, y), line, font=font(96), fill=fill)
        y += 150
    img.save(path, format=fmt)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)

    plate(os.path.join(OUT, "plate_clean.png"), "7ABC123", "PNG")
    plate(os.path.join(OUT, "plate_angled.jpg"), "JHT 2951", "JPEG", angle=-12)
    sign(os.path.join(OUT, "stop_sign.png"), ["STOP"], "PNG", fill="#b3001b")
    sign(os.path.join(OUT, "speed_sign.jpg"), ["SPEED LIMIT 65"], "JPEG")
    sign(os.path.join(OUT, "workzone.png"), ["ROAD WORK", "AHEAD"], "PNG")
    sign(os.path.join(OUT, "plaque.tiff"), ["35"], "TIFF")

    print(f"Testbilder erzeugt in: {os.path.abspath(OUT)}")
    for name in sorted(os.listdir(OUT)):
        print(" -", name)


if __name__ == "__main__":
    main()
