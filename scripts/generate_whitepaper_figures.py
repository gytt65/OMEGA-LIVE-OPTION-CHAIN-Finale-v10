#!/usr/bin/env python3
"""
Generate simple whitepaper figures for the OMEGA / NIRV documents.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUTDIR = ROOT / "docs" / "figures"

W = 1800
H = 1100
BG = "#F7F3EB"
TEXT = "#1F2430"
ACCENT = "#0F3557"
ACCENT_2 = "#6A8EAE"
ACCENT_SOFT = "#C8D5E3"
MUTED = "#5D6877"
BOX = "#FFFFFF"
BOX_2 = "#EEF2F6"
BOX_3 = "#E8F0F3"
RULE = "#CAD4DE"


def font_path(name: str) -> str:
    for candidate in [
        f"/System/Library/Fonts/Supplemental/{name}",
        f"/System/Library/Fonts/{name}",
    ]:
        if Path(candidate).exists():
            return candidate
    raise FileNotFoundError(name)


FONTS = {
    "title": ImageFont.truetype(font_path("Arial Bold.ttf"), 42),
    "sub": ImageFont.truetype(font_path("Georgia Bold.ttf"), 30),
    "body": ImageFont.truetype(font_path("Georgia.ttf"), 24),
    "small": ImageFont.truetype(font_path("Arial.ttf"), 20),
}


def text_w(font, text: str) -> int:
    b = font.getbbox(text)
    return b[2] - b[0]


def line_h(font, extra: int = 0) -> int:
    b = font.getbbox("Ag")
    return (b[3] - b[1]) + extra


def wrap(text: str, font, width: int) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines = [words[0]]
    for word in words[1:]:
        cand = f"{lines[-1]} {word}"
        if text_w(font, cand) <= width:
            lines[-1] = cand
        else:
            lines.append(word)
    return lines


def canvas(title: str, subtitle: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((50, 50, W - 50, H - 50), radius=32, fill="#FBF9F4", outline=RULE, width=4)
    d.rectangle((50, 50, W - 50, 170), fill=ACCENT)
    d.text((95, 210), title, font=FONTS["title"], fill=ACCENT)
    d.text((95, 270), subtitle, font=FONTS["small"], fill=MUTED)
    return img, d


def box(draw: ImageDraw.ImageDraw, xy, fill, title, body=None, title_fill=ACCENT):
    x1, y1, x2, y2 = xy
    draw.rounded_rectangle(xy, radius=24, fill=fill, outline=RULE, width=3)
    draw.text((x1 + 28, y1 + 22), title, font=FONTS["sub"], fill=title_fill)
    if body:
        y = y1 + 74
        for line in body:
            for wrapped in wrap(line, FONTS["body"], (x2 - x1) - 56):
                draw.text((x1 + 28, y), wrapped, font=FONTS["body"], fill=TEXT)
                y += line_h(FONTS["body"], 8)


def arrow(draw: ImageDraw.ImageDraw, p1: Tuple[int, int], p2: Tuple[int, int], fill=ACCENT):
    draw.line((p1, p2), fill=fill, width=8)
    x1, y1 = p1
    x2, y2 = p2
    if abs(x2 - x1) >= abs(y2 - y1):
        sign = 1 if x2 > x1 else -1
        tip = (x2, y2)
        left = (x2 - 26 * sign, y2 - 14)
        right = (x2 - 26 * sign, y2 + 14)
    else:
        sign = 1 if y2 > y1 else -1
        tip = (x2, y2)
        left = (x2 - 14, y2 - 26 * sign)
        right = (x2 + 14, y2 - 26 * sign)
    draw.polygon([tip, left, right], fill=fill)


def make_architecture() -> Path:
    img, d = canvas(
        "Figure 1. OMEGA / NIRV Architecture",
        "From structured fair value to residual correction and actionability",
    )
    box(
        d,
        (120, 380, 530, 860),
        BOX_2,
        "Inputs",
        [
            "Spot, strike, expiry, rates",
            "India VIX, flows, PCR",
            "Returns, chain context",
            "Bid/ask and liquidity state",
        ],
    )
    box(
        d,
        (670, 320, 1130, 920),
        BOX,
        "NIRV Core",
        [
            "India feature engine",
            "HMM regime detector",
            "Regime-adaptive IV surface",
            "Heston + jump pricing",
            "Bootstrap confidence and Greeks",
        ],
    )
    box(
        d,
        (1260, 300, 1680, 940),
        BOX_3,
        "OMEGA Overlay",
        [
            "Residual ML correction",
            "Conformal interval",
            "Anomaly / efficiency scoring",
            "Sentiment and behavior",
            "Actionability and reliability gates",
        ],
    )
    box(
        d,
        (670, 960, 1130, 1030),
        "#FFF6E8",
        "Outputs",
        ["Fair value, interval, signal, trade plan"],
        title_fill="#8A5A11",
    )

    arrow(d, (530, 620), (670, 620))
    arrow(d, (1130, 620), (1260, 620))
    arrow(d, (900, 920), (900, 960), fill=ACCENT_2)

    out = OUTDIR / "omega_nirv_architecture.png"
    img.save(out)
    return out


def make_runtime_flow() -> Path:
    img, d = canvas(
        "Figure 2. Runtime Decision Flow",
        "The single-option inference pipeline from raw market state to final actionability",
    )
    steps = [
        "1. Ingest market state",
        "2. Compute India features",
        "3. Detect regime",
        "4. Build IV surface",
        "5. Price option",
        "6. Compute PoP and confidence",
        "7. Generate NIRV base signal",
        "8. Extract OMEGA features",
        "9. Predict residual",
        "10. Score anomaly and sentiment",
        "11. Apply gates",
        "12. Return fair value and signal",
    ]
    x1, y1 = 120, 360
    box_w, box_h = 360, 86
    gap_x, gap_y = 95, 52
    positions = []
    for idx, step in enumerate(steps):
        row = idx // 3
        col = idx % 3
        x = x1 + col * (box_w + gap_x)
        y = y1 + row * (box_h + gap_y)
        positions.append((x, y, x + box_w, y + box_h))
        fill = BOX if idx < 7 else BOX_3 if idx < 11 else "#FFF6E8"
        title_fill = ACCENT if idx < 11 else "#8A5A11"
        box(d, (x, y, x + box_w, y + box_h), fill, step, title_fill=title_fill)

    for idx in range(len(positions) - 1):
        x1b, y1b, x2b, y2b = positions[idx]
        x1n, y1n, x2n, y2n = positions[idx + 1]
        if (idx + 1) % 3 != 0:
            arrow(d, (x2b, (y1b + y2b) // 2), (x1n, (y1n + y2n) // 2))
        else:
            arrow(d, ((x1b + x2b) // 2, y2b), ((x1n + x2n) // 2, y1n))

    out = OUTDIR / "omega_nirv_runtime_flow.png"
    img.save(out)
    return out


def make_learning_loop() -> Path:
    img, d = canvas(
        "Figure 3. Learning And Calibration Loop",
        "How live observations feed back into the residual corrector",
    )
    nodes = {
        "predict": (260, 430, 640, 560),
        "record": (740, 260, 1120, 390),
        "observe": (1240, 430, 1620, 560),
        "residual": (740, 760, 1120, 890),
    }
    box(d, nodes["predict"], BOX_2, "Predict", ["Run NIRV, then OMEGA residual and gating"])
    box(d, nodes["record"], BOX, "Record", ["Store features, fair value, interval, signal"])
    box(d, nodes["observe"], BOX_3, "Observe", ["Collect realized market price or outcome"])
    box(d, nodes["residual"], "#FFF6E8", "Recalibrate", ["Compute residual and retrain ML corrector"], title_fill="#8A5A11")

    arrow(d, (640, 495), (740, 325))
    arrow(d, (1120, 325), (1240, 495))
    arrow(d, (1430, 560), (1030, 760), fill=ACCENT_2)
    arrow(d, (740, 825), (450, 560), fill=ACCENT_2)

    center_x, center_y = 930, 560
    d.ellipse((center_x - 85, center_y - 85, center_x + 85, center_y + 85), fill="#F0F5FA", outline=ACCENT_SOFT, width=4)
    d.text((center_x - 56, center_y - 18), "Adaptive", font=FONTS["sub"], fill=ACCENT)
    d.text((center_x - 44, center_y + 20), "loop", font=FONTS["sub"], fill=ACCENT)

    out = OUTDIR / "omega_nirv_learning_loop.png"
    img.save(out)
    return out


def main() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    outputs = [make_architecture(), make_runtime_flow(), make_learning_loop()]
    for out in outputs:
        print(out)


if __name__ == "__main__":
    main()
