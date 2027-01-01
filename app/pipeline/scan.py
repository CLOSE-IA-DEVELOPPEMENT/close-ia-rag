"""Analyse d'une photo (réalité augmentée) : OCR, résumé, dates et zones à surligner."""

import io
import json
import re
from dataclasses import dataclass

import httpx
import pytesseract
from PIL import Image, ImageOps

from app.core.config import get_settings

MAX_SIDE = 1800  # on réduit les photos : l'OCR reste fiable et la réponse plus rapide
MAX_TEXT_FOR_LLM = 6000

MONTHS_FR = "janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|septembre|octobre|novembre|décembre|decembre"
MONTHS_EN = "january|february|march|april|may|june|july|august|september|october|november|december"
DAYS = "lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche|monday|tuesday|wednesday|thursday|friday|saturday|sunday"

DATE_PATTERNS = [
    re.compile(rf"\b(?:(?:{DAYS})\s+)?\d{{1,2}}(?:er|st|nd|rd|th)?\s+(?:{MONTHS_FR}|{MONTHS_EN})(?:\s+\d{{4}})?\b", re.I),
    re.compile(rf"\b(?:{MONTHS_EN})\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b", re.I),
    re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b"),
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(rf"\b(?:{DAYS})\b", re.I),
]
TIME_PATTERN = re.compile(r"\b(?:[01]?\d|2[0-3])\s?(?:h|H|:)\s?(?:[0-5]\d)?\b")
EMAIL_PATTERN = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_PATTERN = re.compile(r"(?<!\d)\+?\d[\d .-]{7,}\d(?!\d)")


@dataclass
class _Word:
    text: str
    start: int  # position dans le texte de la ligne
    end: int
    x: int
    y: int
    w: int
    h: int


def _prepare(file_bytes: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(file_bytes))
    image = ImageOps.exif_transpose(image)
    image.load()
    image = image.convert("RGB")
    longest = max(image.size)
    if longest > MAX_SIDE:
        ratio = MAX_SIDE / longest
        image = image.resize((round(image.width * ratio), round(image.height * ratio)), Image.LANCZOS)
    return image


def _read_lines(image: Image.Image) -> list[list[_Word]]:
    data = pytesseract.image_to_data(image, lang="fra+eng", output_type=pytesseract.Output.DICT)
    grouped: dict[tuple[int, int, int], list[_Word]] = {}
    for index, raw in enumerate(data["text"]):
        text = (raw or "").strip()
        try:
            confidence = float(data["conf"][index])
        except (TypeError, ValueError):
            confidence = -1
        if not text or confidence < 30:
            continue
        key = (data["block_num"][index], data["par_num"][index], data["line_num"][index])
        grouped.setdefault(key, []).append(
            _Word(text, 0, 0, data["left"][index], data["top"][index], data["width"][index], data["height"][index])
        )
    lines: list[list[_Word]] = []
    for key in sorted(grouped):
        words = grouped[key]
        cursor = 0
        for word in words:
            word.start = cursor
            word.end = cursor + len(word.text)
            cursor = word.end + 1  # un espace entre les mots
        lines.append(words)
    return lines


def _line_text(words: list[_Word]) -> str:
    return " ".join(word.text for word in words)


def _box_for(words: list[_Word], start: int, end: int) -> dict | None:
    hit = [word for word in words if word.end > start and word.start < end]
    if not hit:
        return None
    left = min(word.x for word in hit)
    top = min(word.y for word in hit)
    right = max(word.x + word.w for word in hit)
    bottom = max(word.y + word.h for word in hit)
    return {"x": left, "y": top, "w": right - left, "h": bottom - top}


def _find_highlights(lines: list[list[_Word]]) -> tuple[list[dict], list[str]]:
    highlights: list[dict] = []
    dates: list[str] = []
    taken: list[tuple[int, int, int]] = []  # (ligne, début, fin) déjà utilisés
    for line_index, words in enumerate(lines):
        text = _line_text(words)
        rules = [("date", pattern) for pattern in DATE_PATTERNS]
        rules += [("contact", EMAIL_PATTERN), ("contact", PHONE_PATTERN), ("time", TIME_PATTERN)]
        for kind, pattern in rules:
            for match in pattern.finditer(text):
                span = (line_index, match.start(), match.end())
                if any(span[0] == t[0] and span[1] < t[2] and t[1] < span[2] for t in taken):
                    continue
                box = _box_for(words, match.start(), match.end())
                if not box:
                    continue
                taken.append(span)
                value = match.group(0).strip()
                highlights.append({"kind": kind, "text": value, "box": box})
                if kind == "date" and value.lower() not in {d.lower() for d in dates}:
                    dates.append(value)
    return highlights, dates


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text) if len(part.strip()) > 3]


def _extractive(text: str, question: str | None, lines: list[str]) -> dict:
    sentences = _sentences("\n".join(lines))
    summary = " ".join(sentences[:3])[:420]
    with_dates = [s for s in sentences if any(p.search(s) for p in DATE_PATTERNS) or TIME_PATTERN.search(s)]
    chosen = with_dates[:4] or sorted(sentences, key=len, reverse=True)[:3]
    answer = None
    if question:
        terms = {t for t in re.findall(r"\w{4,}", question.lower())}
        scored = sorted(sentences, key=lambda s: len(terms & set(re.findall(r"\w{4,}", s.lower()))), reverse=True)
        if scored and terms & set(re.findall(r"\w{4,}", scored[0].lower())):
            answer = scored[0]
    return {"summary": summary, "keyPoints": chosen, "answer": answer, "model": "extractive"}


def _prompt(text: str, question: str | None, language_name: str) -> str:
    ask = ("\nQuestion de l'élève sur ce document : " + json.dumps(question, ensure_ascii=False)) if question else ""
    answer_field = '"réponse courte à la question"' if question else "null"
    return (
        "Tu aides un élève qui a photographié un document (circulaire, règlement, affiche, emploi du temps…).\n"
        f"Réponds uniquement en {language_name}. Appuie-toi UNIQUEMENT sur le texte lu ci-dessous ; "
        "s'il est illisible ou insuffisant, dis-le.\n"
        'Réponds par un objet JSON strict, sans texte autour : {"summary": "résumé en 2 à 3 phrases", '
        '"keyPoints": ["3 à 5 points essentiels, dates et obligations en priorité"], '
        '"answer": ' + answer_field + "}\n"
        f"{ask}\n\nTEXTE LU :\n{text[:MAX_TEXT_FOR_LLM]}"
    )


def _call_llm(prompt: str) -> tuple[str, str]:
    settings = get_settings()
    provider = settings.llm_provider.lower()
    if provider == "google" and settings.google_api_key:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=settings.google_api_key)
        response = client.models.generate_content(
            model=settings.llm_model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.1, response_mime_type="application/json"),
        )
        if not response.text:
            raise RuntimeError("Aucune réponse du modèle.")
        return response.text, settings.llm_model
    if provider == "openai" and settings.openai_api_key:
        response = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.openai_api_key}"},
            json={
                "model": settings.llm_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
            },
            timeout=45,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"], settings.llm_model
    raise RuntimeError("Aucun modèle configuré.")


def _parse_json(raw: str) -> dict:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned, flags=re.M).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("JSON introuvable")
    return json.loads(cleaned[start : end + 1])


def analyze_image(file_bytes: bytes, language: str = "fr", question: str | None = None) -> dict:
    image = _prepare(file_bytes)
    lines = _read_lines(image)
    line_texts = [_line_text(words) for words in lines]
    text = "\n".join(line_texts).strip()
    highlights, dates = _find_highlights(lines)
    result = {
        "text": text,
        "summary": "",
        "keyPoints": [],
        "dates": dates,
        "answer": None,
        "image": {"width": image.width, "height": image.height},
        "highlights": highlights,
        "model": "none",
    }
    if len(text) < 12:
        return result  # rien de lisible : l'application affiche « aucun texte détecté »

    language_name = "English" if language == "en" else "français"
    try:
        raw, model = _call_llm(_prompt(text, question, language_name))
        parsed = _parse_json(raw)
        points = parsed.get("keyPoints")
        answer = parsed.get("answer")
        result.update(
            summary=str(parsed.get("summary") or "").strip(),
            keyPoints=[str(p).strip() for p in points if str(p).strip()][:6] if isinstance(points, list) else [],
            answer=str(answer).strip() if isinstance(answer, str) and answer.strip() else None,
            model=model,
        )
        if result["summary"]:
            return result
    except Exception:
        pass  # modèle absent, quota ou réponse illisible : on retombe sur le résumé simple
    result.update(_extractive(text, question, line_texts))
    return result
