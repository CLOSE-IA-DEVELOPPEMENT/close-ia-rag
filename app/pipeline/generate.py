import asyncio
import json
from collections.abc import AsyncIterator

import httpx

from app.core.config import get_settings


def _build_prompt(question: str, passages: list[dict]) -> str:
    context = "\n\n".join(
        f"[Source {index + 1}: {item['title'] or 'Document'}, page {item['page'] or 'N/A'}]\n{item['text']}"
        for index, item in enumerate(passages)
    )
    return (
        "Tu es un assistant documentaire. Réponds uniquement à partir du contexte fourni. "
        "Si le contexte est insuffisant, dis-le explicitement. "
        "Réponds en français, de façon concise, puis cite les sources avec [Source N].\n\n"
        f"QUESTION:\n{question}\n\nCONTEXTE:\n{context}"
    )


async def generate_answer_stream(
    question: str,
    passages: list[dict],
    history: list[dict[str, str]],
) -> AsyncIterator[str]:
    settings = get_settings()
    prompt = _build_prompt(question, passages)

    if settings.llm_provider.lower() == "google":
        if not settings.google_api_key:
            raise RuntimeError("LLM_PROVIDER=google exige GOOGLE_API_KEY.")
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=settings.google_api_key)
        stream = await client.aio.models.generate_content_stream(
            model=settings.llm_model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.1),
        )
        async for chunk in stream:
            if chunk.text:
                yield chunk.text
        return

    if settings.llm_provider.lower() == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("LLM_PROVIDER=openai exige OPENAI_API_KEY.")
        messages = [
            {
                "role": "system",
                "content": "Tu réponds uniquement à partir des sources fournies.",
            }
        ]
        for turn in history[-6:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": prompt})
        async with (
            httpx.AsyncClient(timeout=60) as client,
            client.stream(
                "POST",
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                json={
                    "model": settings.llm_model,
                    "messages": messages,
                    "temperature": 0.1,
                    "stream": True,
                },
            ) as response,
        ):
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                try:
                    payload = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choices = payload.get("choices", [])
                if choices:
                    delta = choices[0].get("delta", {}).get("content")
                    if isinstance(delta, str) and delta:
                        yield delta
        return

    if settings.llm_provider.lower() != "extractive":
        raise ValueError(f"Fournisseur LLM non pris en charge : {settings.llm_provider}")

    excerpts = [
        f"[Source {index + 1}] {item['text'][:700].strip()}"
        for index, item in enumerate(passages[:3])
    ]
    answer = (
        "Réponse fondée sur les passages suivants :\n\n" + "\n\n".join(excerpts)
        if passages
        else "Je ne trouve pas de preuve suffisante dans les documents accessibles pour répondre à cette question."
    )
    for start in range(0, len(answer), 48):
        yield answer[start : start + 48]
        await asyncio.sleep(0)


def generate_answer(
    question: str,
    passages: list[dict],
    history: list[dict[str, str]],
) -> tuple[str, str]:
    if not passages:
        return (
            "Je ne trouve pas de preuve suffisante dans les documents accessibles pour répondre à cette question.",
            "extractive",
        )

    settings = get_settings()
    prompt = _build_prompt(question, passages)

    if settings.llm_provider.lower() == "google" and settings.google_api_key:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=settings.google_api_key)
        response = client.models.generate_content(
            model=settings.llm_model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.1),
        )
        if response.text:
            return response.text, settings.llm_model
        raise RuntimeError("Le fournisseur Google n'a renvoyé aucune réponse.")
    if settings.llm_provider.lower() == "google":
        raise RuntimeError("LLM_PROVIDER=google exige GOOGLE_API_KEY.")

    if settings.llm_provider.lower() == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("LLM_PROVIDER=openai exige OPENAI_API_KEY.")
        messages = [
            {
                "role": "system",
                "content": "Tu réponds uniquement à partir des sources fournies.",
            }
        ]
        for turn in history[-6:]:
            role = turn.get("role")
            content = turn.get("content")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": prompt})
        response = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.openai_api_key}"},
            json={
                "model": settings.llm_model,
                "messages": messages,
                "temperature": 0.1,
            },
            timeout=60,
        )
        response.raise_for_status()
        answer = response.json()["choices"][0]["message"]["content"]
        return answer, settings.llm_model

    if settings.llm_provider.lower() != "extractive":
        raise ValueError(f"Fournisseur LLM non pris en charge : {settings.llm_provider}")

    excerpts = [
        f"[Source {index + 1}] {item['text'][:700].strip()}"
        for index, item in enumerate(passages[:3])
    ]
    return (
        "Réponse fondée sur les passages suivants :\n\n" + "\n\n".join(excerpts),
        "extractive",
    )