"""Localisation d'un extrait cité : rend la page et entoure les mots correspondants."""
import io
import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher

import fitz
import pytesseract
from PIL import Image, ImageDraw, ImageOps

MAX_IMAGE_SIDE = 1800
PDF_SCALE = 2.0
HIGHLIGHT_FILL = (255, 214, 0, 95)
HIGHLIGHT_LINE = (230, 120, 0, 255)


@dataclass
class Located:
    png: bytes
    count: int  # nombre de zones entourées (0 = passage non retrouvé)
    page: int
    page_count: int
    focus_y: float = 0.0  # hauteur (0 à 1) du premier passage entouré, pour faire défiler jusqu'à lui


@dataclass
class _W:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    line: tuple  # identifiant de la ligne, pour regrouper les mots


def _norm(value: str) -> str:
    plain = unicodedata.normalize("NFKD", value.lower())
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return re.sub(r"[\W_]+", "", plain)


def _pdf_words(page: "fitz.Page") -> list[_W]:
    return [_W(w[4], w[0], w[1], w[2], w[3], (w[5], w[6])) for w in page.get_text("words")]


def _ocr_words(image: Image.Image, scale: float) -> list[_W]:
    data = pytesseract.image_to_data(image, lang="fra+eng", output_type=pytesseract.Output.DICT)
    words: list[_W] = []
    for index, text in enumerate(data["text"]):
        if not text or not text.strip() or float(data["conf"][index]) < 0:
            continue
        x, y, w, h = data["left"][index], data["top"][index], data["width"][index], data["height"][index]
        line = (data["block_num"][index], data["par_num"][index], data["line_num"][index])
        words.append(_W(text, x / scale, y / scale, (x + w) / scale, (y + h) / scale, line))
    return words


def match_words(words: list[_W], excerpt: str) -> list[_W]:
    """Mots de la page qui forment le passage cité (alignement tolérant aux différences d'OCR)."""
    page_tokens = [(_norm(w.text), i) for i, w in enumerate(words)]
    page_tokens = [(t, i) for t, i in page_tokens if t]
    target = [t for t in (_norm(x) for x in excerpt.split()) if t]
    if not page_tokens or not target:
        return []
    matcher = SequenceMatcher(None, [t for t, _ in page_tokens], target, autojunk=False)
    minimum = 1 if len(target) <= 3 else 2
    picked: list[int] = []
    for block in matcher.get_matching_blocks():
        if block.size >= minimum:
            picked.extend(range(block.a, block.a + block.size))
    if not picked or len(picked) < max(1, int(len(target) * 0.3)):
        return []
    picked.sort()
    # Comble les petits trous (mot mal lu, tiret, ponctuation) pour garder un passage continu.
    filled: list[int] = []
    for position in picked:
        if filled and 1 < position - filled[-1] <= 4:
            filled.extend(range(filled[-1] + 1, position))
        filled.append(position)
    return [words[page_tokens[p][1]] for p in filled]


def _line_rects(words: list[_W]) -> list[tuple[float, float, float, float]]:
    lines: dict[tuple, list[_W]] = {}
    for word in words:
        lines.setdefault(word.line, []).append(word)
    rects = []
    for group in lines.values():
        rects.append((min(w.x0 for w in group), min(w.y0 for w in group), max(w.x1 for w in group), max(w.y1 for w in group)))
    return sorted(rects, key=lambda r: (r[1], r[0]))


def _draw(image: Image.Image, rects: list[tuple[float, float, float, float]], scale: float) -> bytes:
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    pad = 3
    for x0, y0, x1, y1 in rects:
        box = (x0 * scale - pad, y0 * scale - pad, x1 * scale + pad, y1 * scale + pad)
        draw.rounded_rectangle(box, radius=4, fill=HIGHLIGHT_FILL, outline=HIGHLIGHT_LINE, width=3)
    buffer = io.BytesIO()
    Image.alpha_composite(base, overlay).convert("RGB").save(buffer, "PNG", optimize=True)
    return buffer.getvalue()


def locate_in_pdf(data: bytes, page_number: int, excerpt: str) -> Located:
    document = fitz.open(stream=data, filetype="pdf")
    try:
        total = document.page_count
        number = min(max(page_number, 1), total)
        page = document[number - 1]
        pixmap = page.get_pixmap(matrix=fitz.Matrix(PDF_SCALE, PDF_SCALE), alpha=False)
        image = Image.open(io.BytesIO(pixmap.tobytes("png")))
        words = _pdf_words(page)
        if len(words) < 5:  # page numérisée : pas de texte natif, on lit l'image
            words = _ocr_words(image, PDF_SCALE)
        rects = _line_rects(match_words(words, excerpt)) if excerpt.strip() else []
        focus = ((rects[0][1] + rects[0][3]) / 2 / page.rect.height) if rects else 0.0
        return Located(_draw(image, rects, PDF_SCALE), len(rects), number, total, round(focus, 4))
    finally:
        document.close()


def locate_in_image(data: bytes, excerpt: str) -> Located:
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    image.load()
    if max(image.size) > MAX_IMAGE_SIDE:
        image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    words = _ocr_words(image, 1.0)
    rects = _line_rects(match_words(words, excerpt)) if excerpt.strip() else []
    focus = ((rects[0][1] + rects[0][3]) / 2 / image.height) if rects else 0.0
    return Located(_draw(image, rects, 1.0), len(rects), 1, 1, round(focus, 4))
