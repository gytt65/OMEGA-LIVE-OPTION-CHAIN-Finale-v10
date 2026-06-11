#!/usr/bin/env python3
"""
Render a simple Markdown report into a styled multi-page PDF using Pillow.

Supported Markdown subset:
- # H1
- ## H2
- ### H3
- paragraphs
- bullet lines starting with "- "
- numbered lines like "1. "

The output is an image-based PDF, which is portable and requires no
external PDF toolchain.
"""

from __future__ import annotations

import argparse
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

from PIL import Image, ImageColor, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "docs" / "OMEGA_Explanation_Report.md"
DEFAULT_OUTPUT = ROOT / "OMEGA_Explanation_Report.pdf"

PAGE_W = 1654
PAGE_H = 2339
MARGIN_X = 150
TOP_MARGIN = 170
BOTTOM_MARGIN = 140
CONTENT_W = PAGE_W - 2 * MARGIN_X

BG = "#F8F5EE"
TEXT = "#1F2430"
MUTED = "#5B6472"
ACCENT = "#0F3557"
ACCENT_SOFT = "#C8D5E3"
RULE = "#D7D0C3"
SECTION_BG = "#EEF2F6"


@dataclass
class Block:
    kind: str
    text: str
    extra: str = ""


def _font_path(name: str) -> str:
    candidates = [
        f"/System/Library/Fonts/Supplemental/{name}",
        f"/System/Library/Fonts/{name}",
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(name)


FONTS = {
    "title": ImageFont.truetype(_font_path("NewYork.ttf"), 72),
    "subtitle": ImageFont.truetype(_font_path("Georgia Italic.ttf"), 30),
    "meta": ImageFont.truetype(_font_path("Arial.ttf"), 24),
    "h2": ImageFont.truetype(_font_path("Arial Bold.ttf"), 34),
    "h3": ImageFont.truetype(_font_path("Georgia Bold.ttf"), 28),
    "body": ImageFont.truetype(_font_path("Georgia.ttf"), 24),
    "body_bold": ImageFont.truetype(_font_path("Georgia Bold.ttf"), 24),
    "mono": ImageFont.truetype(_font_path("Courier New.ttf"), 22),
    "small": ImageFont.truetype(_font_path("Arial.ttf"), 18),
    "small_bold": ImageFont.truetype(_font_path("Arial Bold.ttf"), 18),
}


def clean_inline(text: str) -> str:
    text = text.replace("`", "")
    text = text.replace("**", "")
    text = text.replace("*", "")
    text = text.replace("->", "->")
    return re.sub(r"\s+", " ", text).strip()


def parse_markdown(text: str) -> List[Block]:
    lines = text.splitlines()
    blocks: List[Block] = []
    paragraph: List[str] = []
    in_math = False
    math_lines: List[str] = []
    in_code = False
    code_lines: List[str] = []

    def flush_paragraph() -> None:
        nonlocal paragraph
        if paragraph:
            joined = clean_inline(" ".join(x.strip() for x in paragraph))
            if joined:
                blocks.append(Block("p", joined))
            paragraph = []

    for raw in lines:
        line = raw.rstrip()
        stripped = line.strip()

        if stripped.startswith("```"):
            flush_paragraph()
            if in_code:
                body = "\n".join(code_lines).strip()
                if body:
                    blocks.append(Block("code", body))
                in_code = False
                code_lines = []
            else:
                in_code = True
                code_lines = []
            continue

        if in_code:
            code_lines.append(line)
            continue

        if stripped == "$$":
            flush_paragraph()
            if in_math:
                body = "\n".join(math_lines).strip()
                if body:
                    blocks.append(Block("math", body))
                in_math = False
                math_lines = []
            else:
                in_math = True
                math_lines = []
            continue

        if in_math:
            math_lines.append(line)
            continue

        if not stripped:
            flush_paragraph()
            continue

        image_match = re.match(r"^!\[(.*?)\]\((.*?)\)$", stripped)
        if image_match:
            flush_paragraph()
            caption, path = image_match.groups()
            blocks.append(Block("image", clean_inline(caption), path.strip()))
            continue

        if stripped.startswith("# "):
            flush_paragraph()
            blocks.append(Block("h1", clean_inline(stripped[2:])))
            continue

        if stripped.startswith("## "):
            flush_paragraph()
            blocks.append(Block("h2", clean_inline(stripped[3:])))
            continue

        if stripped.startswith("### "):
            flush_paragraph()
            blocks.append(Block("h3", clean_inline(stripped[4:])))
            continue

        if stripped.startswith("- "):
            flush_paragraph()
            blocks.append(Block("bullet", clean_inline(stripped[2:])))
            continue

        if re.match(r"^\d+\.\s+", stripped):
            flush_paragraph()
            blocks.append(Block("number", clean_inline(stripped)))
            continue

        paragraph.append(stripped)

    flush_paragraph()
    if in_math and math_lines:
        blocks.append(Block("math", "\n".join(math_lines).strip()))
    if in_code and code_lines:
        blocks.append(Block("code", "\n".join(code_lines).strip()))
    return blocks


def line_height(font: ImageFont.FreeTypeFont, extra: int = 0) -> int:
    bbox = font.getbbox("Ag")
    return (bbox[3] - bbox[1]) + extra


def text_width(font: ImageFont.FreeTypeFont, text: str) -> int:
    bbox = font.getbbox(text)
    return bbox[2] - bbox[0]


def wrap_text(text: str, font: ImageFont.FreeTypeFont, width: int) -> List[str]:
    words = text.split()
    if not words:
        return [""]
    lines: List[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        if text_width(font, candidate) <= width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def make_page() -> Image.Image:
    return Image.new("RGB", (PAGE_W, PAGE_H), ImageColor.getrgb(BG))


def decorate_body_page(draw: ImageDraw.ImageDraw, page_num: int, running_title: str) -> None:
    draw.line((MARGIN_X, 110, PAGE_W - MARGIN_X, 110), fill=ACCENT_SOFT, width=3)
    draw.text((MARGIN_X, 72), running_title, font=FONTS["small_bold"], fill=ACCENT)
    page_label = f"{page_num}"
    pw = text_width(FONTS["small"], page_label)
    draw.text((PAGE_W - MARGIN_X - pw, 72), page_label, font=FONTS["small"], fill=MUTED)
    draw.line((MARGIN_X, PAGE_H - 95, PAGE_W - MARGIN_X, PAGE_H - 95), fill=RULE, width=2)
    footer = running_title[:72]
    draw.text((MARGIN_X, PAGE_H - 78), footer, font=FONTS["small"], fill=MUTED)


def render_cover(title: str, subtitle_lines: Sequence[str]) -> Image.Image:
    page = make_page()
    draw = ImageDraw.Draw(page)

    draw.rounded_rectangle((110, 120, PAGE_W - 110, PAGE_H - 120), radius=36, fill="#FBF9F4", outline=ACCENT_SOFT, width=4)
    draw.rectangle((110, 120, PAGE_W - 110, 330), fill=ACCENT)

    y = 450
    title_lines = wrap_text(title, FONTS["title"], CONTENT_W)
    for line in title_lines:
        draw.text((MARGIN_X, y), line, font=FONTS["title"], fill=ACCENT)
        y += line_height(FONTS["title"], 10)

    y += 20
    for line in subtitle_lines[:3]:
        wrapped = wrap_text(line, FONTS["subtitle"], CONTENT_W)
        for subline in wrapped:
            draw.text((MARGIN_X, y), subline, font=FONTS["subtitle"], fill=MUTED)
            y += line_height(FONTS["subtitle"], 8)

    quote_y = PAGE_H - 520
    draw.line((MARGIN_X, quote_y, MARGIN_X + 160, quote_y), fill="#B48A4A", width=4)
    quote = (
        "A practical quant architecture:\n"
        "structured valuation first,\n"
        "residual learning second,\n"
        "uncertainty before action."
    )
    for idx, line in enumerate(quote.splitlines()):
        font = FONTS["h3"] if idx == 0 else FONTS["body"]
        draw.text((MARGIN_X, quote_y + 40 + idx * 50), line, font=font, fill=TEXT)

    return page


def draw_paragraph(draw: ImageDraw.ImageDraw, y: int, text: str, font: ImageFont.FreeTypeFont) -> int:
    for line in wrap_text(text, font, CONTENT_W):
        draw.text((MARGIN_X, y), line, font=font, fill=TEXT)
        y += line_height(font, 10)
    return y


def draw_bullet(draw: ImageDraw.ImageDraw, y: int, text: str, bullet_prefix: str) -> int:
    indent = 36
    x_text = MARGIN_X + indent
    lines = wrap_text(text, FONTS["body"], CONTENT_W - indent)
    draw.text((MARGIN_X, y), bullet_prefix, font=FONTS["body_bold"], fill=ACCENT)
    for idx, line in enumerate(lines):
        draw.text((x_text, y), line, font=FONTS["body"], fill=TEXT)
        y += line_height(FONTS["body"], 8)
    return y


def draw_math_block(draw: ImageDraw.ImageDraw, y: int, text: str) -> int:
    padding_x = 28
    padding_y = 22
    lines: List[str] = []
    for raw_line in text.splitlines():
        stripped = raw_line.rstrip()
        if not stripped:
            lines.append("")
            continue
        wrapped = wrap_text(stripped, FONTS["mono"], CONTENT_W - 2 * padding_x)
        lines.extend(wrapped if wrapped else [""])

    block_h = max(1, len(lines)) * line_height(FONTS["mono"], 8) + 2 * padding_y
    draw.rounded_rectangle(
        (MARGIN_X, y, PAGE_W - MARGIN_X, y + block_h),
        radius=20,
        fill="#F1F4F8",
        outline=ACCENT_SOFT,
        width=3,
    )
    cy = y + padding_y
    for line in lines:
        draw.text((MARGIN_X + padding_x, cy), line, font=FONTS["mono"], fill=TEXT)
        cy += line_height(FONTS["mono"], 8)
    return y + block_h


def draw_image_block(
    page: Image.Image,
    draw: ImageDraw.ImageDraw,
    y: int,
    image_path: Path,
    caption: str,
    available_h: int,
) -> int:
    img = Image.open(image_path).convert("RGB")
    max_w = CONTENT_W
    max_h = max(available_h - 70, 260)
    img.thumbnail((max_w, max_h))
    x = MARGIN_X + (CONTENT_W - img.width) // 2
    page.paste(img, (x, y))
    y += img.height + 14
    if caption:
        caption_lines = wrap_text(caption, FONTS["small"], CONTENT_W)
        for line in caption_lines:
            cw = text_width(FONTS["small"], line)
            draw.text((MARGIN_X + (CONTENT_W - cw) // 2, y), line, font=FONTS["small"], fill=MUTED)
            y += line_height(FONTS["small"], 6)
    return y


def needs_new_page(y: int, required: int) -> bool:
    return y + required > PAGE_H - BOTTOM_MARGIN


def render_body(blocks: Sequence[Block], running_title: str, base_dir: Path) -> List[Image.Image]:
    pages: List[Image.Image] = []
    page_num = 1
    page = make_page()
    draw = ImageDraw.Draw(page)
    decorate_body_page(draw, page_num, running_title)
    y = TOP_MARGIN

    for block in blocks:
        if block.kind == "h2":
            if y > TOP_MARGIN + 120:
                pages.append(page)
                page_num += 1
                page = make_page()
                draw = ImageDraw.Draw(page)
                decorate_body_page(draw, page_num, running_title)
                y = TOP_MARGIN

            box_h = 82
            if needs_new_page(y, box_h + 60):
                pages.append(page)
                page_num += 1
                page = make_page()
                draw = ImageDraw.Draw(page)
                decorate_body_page(draw, page_num, running_title)
                y = TOP_MARGIN

            draw.rounded_rectangle((MARGIN_X - 20, y - 14, PAGE_W - MARGIN_X + 20, y + box_h - 18), radius=20, fill=SECTION_BG)
            draw.text((MARGIN_X, y), block.text, font=FONTS["h2"], fill=ACCENT)
            y += box_h
            continue

        if block.kind == "h3":
            required = line_height(FONTS["h3"], 20) + 20
            if needs_new_page(y, required):
                pages.append(page)
                page_num += 1
                page = make_page()
                draw = ImageDraw.Draw(page)
                decorate_body_page(draw, page_num, running_title)
                y = TOP_MARGIN
            draw.text((MARGIN_X, y), block.text, font=FONTS["h3"], fill=TEXT)
            y += line_height(FONTS["h3"], 22)
            continue

        if block.kind == "p":
            lines = wrap_text(block.text, FONTS["body"], CONTENT_W)
            required = len(lines) * line_height(FONTS["body"], 10) + 18
            if needs_new_page(y, required):
                pages.append(page)
                page_num += 1
                page = make_page()
                draw = ImageDraw.Draw(page)
                decorate_body_page(draw, page_num, running_title)
                y = TOP_MARGIN
            y = draw_paragraph(draw, y, block.text, FONTS["body"])
            y += 18
            continue

        if block.kind == "math":
            lines = []
            for raw_line in block.text.splitlines():
                wrapped = wrap_text(raw_line.strip() or " ", FONTS["mono"], CONTENT_W - 56)
                lines.extend(wrapped if wrapped else [" "])
            required = len(lines) * line_height(FONTS["mono"], 8) + 70
            if needs_new_page(y, required):
                pages.append(page)
                page_num += 1
                page = make_page()
                draw = ImageDraw.Draw(page)
                decorate_body_page(draw, page_num, running_title)
                y = TOP_MARGIN
            y = draw_math_block(draw, y, block.text)
            y += 22
            continue

        if block.kind == "code":
            lines = []
            for raw_line in block.text.splitlines():
                wrapped = wrap_text(raw_line.rstrip() or " ", FONTS["mono"], CONTENT_W - 56)
                lines.extend(wrapped if wrapped else [" "])
            required = len(lines) * line_height(FONTS["mono"], 8) + 70
            if needs_new_page(y, required):
                pages.append(page)
                page_num += 1
                page = make_page()
                draw = ImageDraw.Draw(page)
                decorate_body_page(draw, page_num, running_title)
                y = TOP_MARGIN
            y = draw_math_block(draw, y, block.text)
            y += 22
            continue

        if block.kind == "bullet":
            lines = wrap_text(block.text, FONTS["body"], CONTENT_W - 36)
            required = len(lines) * line_height(FONTS["body"], 8) + 16
            if needs_new_page(y, required):
                pages.append(page)
                page_num += 1
                page = make_page()
                draw = ImageDraw.Draw(page)
                decorate_body_page(draw, page_num, running_title)
                y = TOP_MARGIN
            y = draw_bullet(draw, y, block.text, "-")
            y += 10
            continue

        if block.kind == "number":
            prefix, remainder = block.text.split(" ", 1)
            lines = wrap_text(remainder, FONTS["body"], CONTENT_W - 52)
            required = len(lines) * line_height(FONTS["body"], 8) + 16
            if needs_new_page(y, required):
                pages.append(page)
                page_num += 1
                page = make_page()
                draw = ImageDraw.Draw(page)
                decorate_body_page(draw, page_num, running_title)
                y = TOP_MARGIN
            y = draw_bullet(draw, y, remainder, prefix)
            y += 10
            continue

        if block.kind == "image":
            img_path = (base_dir / block.extra).resolve()
            if not img_path.exists():
                fallback = f"[Missing image] {block.extra}"
                required = line_height(FONTS["body"], 10) + 10
                if needs_new_page(y, required):
                    pages.append(page)
                    page_num += 1
                    page = make_page()
                    draw = ImageDraw.Draw(page)
                    decorate_body_page(draw, page_num, running_title)
                    y = TOP_MARGIN
                draw.text((MARGIN_X, y), fallback, font=FONTS["body"], fill="#8A2D2D")
                y += line_height(FONTS["body"], 12)
                continue
            required = 520
            if needs_new_page(y, required):
                pages.append(page)
                page_num += 1
                page = make_page()
                draw = ImageDraw.Draw(page)
                decorate_body_page(draw, page_num, running_title)
                y = TOP_MARGIN
            y = draw_image_block(page, draw, y, img_path, block.text, PAGE_H - BOTTOM_MARGIN - y)
            y += 24
            continue

    pages.append(page)
    return pages


def build_pdf(input_path: Path, output_path: Path) -> int:
    raw = input_path.read_text(encoding="utf-8")
    blocks = parse_markdown(raw)
    if not blocks or blocks[0].kind != "h1":
        raise ValueError("Expected the report to begin with a level-1 heading.")

    title = blocks[0].text
    preface: List[str] = []
    body_blocks: List[Block] = []
    seen_h2 = False
    for block in blocks[1:]:
        if block.kind == "h2":
            seen_h2 = True
        if seen_h2:
            body_blocks.append(block)
        else:
            if block.kind == "p":
                preface.append(block.text)

    cover = render_cover(title, preface[:3])
    pages = [cover]
    pages.extend(render_body(body_blocks, title, input_path.parent))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rgb_pages = [page.convert("RGB") for page in pages]
    rgb_pages[0].save(output_path, save_all=True, append_images=rgb_pages[1:], resolution=150.0)
    return len(rgb_pages)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?", default=str(DEFAULT_INPUT))
    parser.add_argument("output", nargs="?", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    page_count = build_pdf(input_path, output_path)
    print(f"generated {output_path} ({page_count} pages)")


if __name__ == "__main__":
    main()
