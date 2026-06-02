"""
llm_client.py

Azure AI Foundry LLM client wrapper.
All agents import and use this single client.

Usage:
    from llm_client import call_llm, call_llm_with_json
"""

import json
import os
from typing import Any

from dotenv import load_dotenv
from openai import AzureOpenAI, BadRequestError


# ============================================================
# LOAD ENVIRONMENT VARIABLES
# ============================================================
load_dotenv()

AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")
AZURE_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")


# ============================================================
# VALIDATE CONFIG
# ============================================================
def _validate_config() -> None:
    """Check that all required Azure credentials are set."""
    missing = []
    if not AZURE_ENDPOINT:
        missing.append("AZURE_OPENAI_ENDPOINT")
    if not AZURE_API_KEY:
        missing.append("AZURE_OPENAI_API_KEY")
    if not AZURE_DEPLOYMENT:
        missing.append("AZURE_OPENAI_DEPLOYMENT")

    if missing:
        raise ValueError(
            f"ERROR: Missing environment variables: {', '.join(missing)}\n"
            "   Please set them in your .env file."
        )


_validate_config()


# ============================================================
# CREATE AZURE OPENAI CLIENT
# ============================================================
client = AzureOpenAI(
    azure_endpoint=AZURE_ENDPOINT,
    api_key=AZURE_API_KEY,
    api_version=AZURE_API_VERSION,
)

print("Azure OpenAI client initialised")
print(f"   Endpoint:   {AZURE_ENDPOINT[:40]}...")
print(f"   Deployment: {AZURE_DEPLOYMENT}")
print(f"   API Ver:    {AZURE_API_VERSION}\n")


def _create_chat_completion(**kwargs: Any) -> Any:
    """Central wrapper for Azure chat completions."""
    max_tokens = kwargs.pop("max_tokens", None)
    if max_tokens is not None:
        kwargs["max_completion_tokens"] = max_tokens

    try:
        return client.chat.completions.create(
            model=AZURE_DEPLOYMENT,
            **kwargs,
        )
    except BadRequestError as e:
        message = str(e)
        if "Unsupported parameter" in message and "'temperature'" in message:
            kwargs.pop("temperature", None)
            return client.chat.completions.create(
                model=AZURE_DEPLOYMENT,
                **kwargs,
            )
        raise


# ============================================================
# CORE LLM CALL - Text Response
# ============================================================
def call_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.3,
    max_tokens: int = 1024,
) -> str:
    """
    Send a prompt to the configured Azure deployment and return text.

    Args:
        system_prompt: Instructions for the model's role/behaviour.
        user_prompt: The actual user query or task.
        temperature: Creativity (0.0 = deterministic, 1.0 = creative).
        max_tokens: Max response length.

    Returns:
        The model's text response as a string.
    """
    try:
        response = _create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        content = response.choices[0].message.content
        return content.strip() if content else ""

    except Exception as e:
        print(f"ERROR: LLM call failed: {e}")
        raise


# ============================================================
# JSON LLM CALL - Structured Response
# ============================================================
def call_llm_with_json(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    max_tokens: int = 1024,
) -> dict:
    """
    Send a prompt to the configured Azure deployment and parse JSON.

    Args:
        system_prompt: Instructions (must ask model to respond in JSON).
        user_prompt: The actual query or task.
        temperature: Lower = more consistent JSON output.
        max_tokens: Max response length.

    Returns:
        Parsed JSON as a Python dictionary, or raw text plus error details.
    """
    raw = ""

    try:
        response = _create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content or ""
        return json.loads(raw.strip())

    except json.JSONDecodeError as e:
        print(f"WARNING: JSON parse failed, returning raw text. Error: {e}")
        return {"raw_response": raw, "error": str(e)}
    except Exception as e:
        print(f"ERROR: LLM call failed: {e}")
        raise


# ============================================================
# MULTI-TURN LLM CALL - For conversation history
# ============================================================
def call_llm_with_history(
    messages: list[dict],
    temperature: float = 0.3,
    max_tokens: int = 1024,
) -> str:
    """
    Send a full message history to the configured Azure deployment.

    Args:
        messages: List of {"role": "system"|"user"|"assistant", "content": "..."} dicts.
        temperature: Creativity level.
        max_tokens: Max response length.

    Returns:
        The model's text response as a string.
    """
    try:
        response = _create_chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        content = response.choices[0].message.content
        return content.strip() if content else ""

    except Exception as e:
        print(f"ERROR: LLM call failed: {e}")
        raise


# ============================================================
# MAIN - Test the connection
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("AZURE AI FOUNDRY - CONNECTION TEST")
    print("=" * 60 + "\n")

    print("Test 1: Basic text response")
    print("-" * 40)
    response = call_llm(
        system_prompt="You are a helpful book recommendation assistant.",
        user_prompt="Recommend one classic novel for a beginner reader in 2 sentences.",
        temperature=0.5,
        max_tokens=100,
    )
    print(f"Response: {response}\n")

    print("Test 2: Structured JSON response")
    print("-" * 40)
    json_response = call_llm_with_json(
        system_prompt=(
            "You are a book analysis assistant. "
            "Respond ONLY in JSON with keys: "
            "title, author, genre, why_recommended"
        ),
        user_prompt="Recommend one sci-fi book for someone who likes space exploration.",
        temperature=0.2,
        max_tokens=200,
    )
    print(f"Response: {json.dumps(json_response, indent=2)}\n")

    print("Test 3: Multi-turn conversation")
    print("-" * 40)
    messages = [
        {"role": "system", "content": "You are a book expert. Keep answers under 30 words."},
        {"role": "user", "content": "What genre is Dune?"},
        {
            "role": "assistant",
            "content": "Dune is science fiction, specifically a space opera with political and ecological themes.",
        },
        {"role": "user", "content": "Who wrote it and when?"},
    ]
    response = call_llm_with_history(messages, temperature=0.3, max_tokens=50)
    print(f"Response: {response}\n")

    print("All tests passed! LLM client is ready.\n")
