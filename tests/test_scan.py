import io
import os

os.environ["DATABASE_URL"] = "sqlite:///./test-rag.db"
os.environ["EMBEDDING_PROVIDER"] = "local"
os.environ["LLM_PROVIDER"] = "extractive"

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from app.main import app
from app.pipeline.scan import _find_highlights, _Word, analyze_image


def _font(size: int):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    pytest.skip("Aucune police TrueType disponible")


def _page(lines: list[str]) -> bytes:
    image = Image.new("RGB", (1200, 120 + 90 * len(lines)), "white")
    draw = ImageDraw.Draw(image)
    for index, line in enumerate(lines):
        draw.text((60, 60 + index * 90), line, fill="black", font=_font(44))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def test_highlights_map_to_word_boxes():
    words = [_Word("Réunion", 0, 7, 10, 10, 100, 20), _Word("le", 8, 10, 120, 10, 20, 20), _Word("12/05/2026", 11, 21, 150, 10, 200, 20)]
    highlights, dates = _find_highlights([words])
    assert dates == ["12/05/2026"]
    assert highlights[0]["box"] == {"x": 150, "y": 10, "w": 200, "h": 20}


def test_scan_reads_dates_times_and_contacts():
    png = _page(["Reunion des parents le 12 mars 2026", "a 14h30 en salle des fetes", "Contact : secretariat@ecole.cm"])
    result = analyze_image(png, language="fr", question="Quand a lieu la reunion ?")
    assert "reunion" in result["text"].lower()
    kinds = {h["kind"] for h in result["highlights"]}
    assert {"date", "time", "contact"} <= kinds
    assert any("12 mars" in d for d in result["dates"])
    assert result["summary"] and result["keyPoints"]
    assert result["image"]["width"] == 1200
    for h in result["highlights"]:
        box = h["box"]
        assert 0 <= box["x"] < result["image"]["width"] and box["w"] > 0 and box["h"] > 0


def test_blank_image_returns_no_text():
    image = Image.new("RGB", (400, 300), "white")
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    result = analyze_image(buffer.getvalue())
    assert result["text"] == "" and result["summary"] == "" and result["highlights"] == []


def test_endpoint_validates_type_and_returns_json():
    client = TestClient(app)
    bad = client.post("/v1/rag/ar/analyze", files={"image": ("a.txt", b"hello", "text/plain")})
    assert bad.status_code == 415
    ok = client.post(
        "/v1/rag/ar/analyze",
        files={"image": ("scan.png", _page(["Examen le 3 juin 2026 a 8h00"]), "image/png")},
        data={"language": "fr"},
    )
    assert ok.status_code == 200
    assert ok.json()["highlights"]
