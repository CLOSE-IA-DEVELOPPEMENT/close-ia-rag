import asyncio
import json
import logging
from collections.abc import AsyncIterator

import httpx

from app.core.config import get_settings

logger = logging.getLogger(__name__)


def _language_rule(language_name: str | None) -> str:
    if language_name:
        return (
            f"Réponds uniquement en {language_name}, même si la question ou les documents "
            "sont dans une autre langue."
        )
    return "Réponds dans la langue de la question."


def _history_block(history: list[dict[str, str]]) -> str:
    # Utilisé quand le fournisseur n'a pas de messages séparés (Google) : les 6 derniers échanges.
    lines = []
    for turn in history[-6:]:
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            speaker = "Utilisateur" if role == "user" else "Assistant"
            lines.append(f"{speaker} : {content[:600]}")
    return "\n".join(lines)


def _build_prompt(
    question: str,
    passages: list[dict],
    language_name: str | None = None,
    history: list[dict[str, str]] | None = None,
) -> str:
    # Les sources sont numérotées [1], [2]… : l'application transforme ces marqueurs en liens.
    context = "\n\n".join(
        f"[{index + 1}] {item['title'] or 'Document'}, page {item['page'] or 'N/A'}\n{item['text']}"
        for index, item in enumerate(passages)
    )
    previous = _history_block(history or [])
    conversation = f"CONVERSATION PRÉCÉDENTE:\n{previous}\n\n" if previous else ""
    return (
        "Tu es un assistant documentaire. Réponds uniquement à partir du contexte fourni. "
        "Si le contexte est insuffisant, dis-le explicitement. "
        f"{_language_rule(language_name)} Sois concis. "
        "Cite tes sources par leur numéro entre crochets, par exemple [1] ou [2], "
        "sans écrire le mot « Source ».\n\n"
        f"{conversation}QUESTION:\n{question}\n\nCONTEXTE:\n{context}"
    )


def _record_usage(usage: dict[str, int] | None, metadata: object | None) -> None:
    # Google envoie des totaux cumulés : le dernier reçu est le bon.
    if usage is None or metadata is None:
        return
    usage["input_tokens"] = getattr(metadata, "prompt_token_count", None) or 0
    usage["output_tokens"] = (getattr(metadata, "candidates_token_count", None) or 0) + (
        getattr(metadata, "thoughts_token_count", None) or 0
    )


async def generate_answer_stream(
    question: str,
    passages: list[dict],
    history: list[dict[str, str]],
    language_name: str | None = None,
    model: str | None = None,
    usage: dict[str, int] | None = None,
) -> AsyncIterator[str]:
    settings = get_settings()
    use_google = settings.llm_provider.lower() == "google"
    # Google reçoit l'historique dans le prompt ; OpenAI le reçoit en messages séparés.
    prompt = _build_prompt(question, passages, language_name, history if use_google else None)

    if settings.llm_provider.lower() == "google":
        if not settings.google_api_key:
            raise RuntimeError("LLM_PROVIDER=google exige GOOGLE_API_KEY.")
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=settings.google_api_key)
        config = types.GenerateContentConfig(temperature=0.1)
        if model:
            # Les modèles plus puissants réfléchissent longtemps avant le premier mot.
            config.thinking_config = types.ThinkingConfig(thinking_level="low")
        stream = await client.aio.models.generate_content_stream(
            model=model or settings.llm_model,
            contents=prompt,
            config=config,
        )
        async for chunk in stream:
            _record_usage(usage, getattr(chunk, "usage_metadata", None))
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


async def stream_with_fallback(
    model: str,
    question: str,
    passages: list[dict],
    history: list[dict[str, str]],
    language_name: str | None = None,
    usage: dict[str, int] | None = None,
) -> AsyncIterator[tuple[str, str]]:
    """Produit (modèle réellement utilisé, texte).

    Si le modèle choisi échoue, tarde ou ne dit rien avant le premier mot, le modèle par défaut
    répond. Après le premier mot, on ne change plus : la réponse serait un mélange des deux.
    """
    settings = get_settings()
    chosen = generate_answer_stream(question, passages, history, language_name, model, usage)
    first = None
    try:
        first = await asyncio.wait_for(anext(chosen, None), settings.llm_fallback_seconds)
    except Exception as error:  # toute panne du modèle choisi déclenche le repli
        logger.warning("Modèle %s indisponible (%s) : repli.", model, type(error).__name__)
    if first is not None:
        yield model, first
        async for delta in chosen:
            yield model, delta
        return
    if usage is not None:
        usage.clear()
    async for delta in generate_answer_stream(
        question, passages, history, language_name, usage=usage
    ):
        yield settings.llm_model, delta


def generate_answer(
    question: str,
    passages: list[dict],
    history: list[dict[str, str]],
    language_name: str | None = None,
) -> tuple[str, str]:
    if not passages:
        return (
            "Je ne trouve pas de preuve suffisante dans les documents accessibles pour répondre à cette question.",
            "extractive",
        )

    settings = get_settings()
    use_google = settings.llm_provider.lower() == "google"
    prompt = _build_prompt(question, passages, language_name, history if use_google else None)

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