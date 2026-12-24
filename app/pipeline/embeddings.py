import hashlib
import math
import re

import httpx

from app.core.config import get_settings


def _local_embedding(text: str, dim: int) -> list[float]:
    vector = [0.0] * dim
    tokens = re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE)
    if not tokens:
        return vector
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        for i in range(0, len(digest), 4):
            position = int.from_bytes(digest[i:i + 4], "big") % dim
            vector[position] += 1.0
    norm = math.sqrt(sum(value * value for value in vector))
    if norm:
        vector = [value / norm for value in vector]
    return vector


def embed_text(
    text: str,
    *,
    is_query: bool = False,
    title: str | None = None,
) -> list[float]:
    settings = get_settings()
    provider = settings.embedding_provider.lower()
    if provider == "google":
        if not settings.google_api_key:
            raise RuntimeError("EMBEDDING_PROVIDER=google exige GOOGLE_API_KEY.")
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=settings.google_api_key)
        input_text = (
            f"task: question answering | query: {text}"
            if is_query
            else f"title: {title or 'none'} | text: {text}"
        )
        response = client.models.embed_content(
            model=settings.embedding_model,
            contents=input_text,
            config=types.EmbedContentConfig(
                output_dimensionality=settings.embedding_dim,
            ),
        )
        values = response.embeddings[0].values
        return [float(value) for value in values]
    if provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("EMBEDDING_PROVIDER=openai exige OPENAI_API_KEY.")
        payload = {"model": settings.embedding_model, "input": text}
        if settings.embedding_model.startswith("text-embedding-3"):
            payload["dimensions"] = settings.embedding_dim
        response = httpx.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {settings.openai_api_key}"},
            json=payload,
            timeout=30,
        )
        response.raise_for_status()
        return [float(value) for value in response.json()["data"][0]["embedding"]]
    if provider != "local":
        raise ValueError(f"Fournisseur d'embeddings non pris en charge : {provider}")
    return _local_embedding(text, settings.embedding_dim)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    size = min(len(left), len(right))
    dot = sum(left[i] * right[i] for i in range(size))
    left_norm = math.sqrt(sum(left[i] * left[i] for i in range(size)))
    right_norm = math.sqrt(sum(right[i] * right[i] for i in range(size)))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)