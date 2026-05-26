"""
generator/llm.py — Send the prompt to Claude (or OpenAI) and get an answer.

This is intentionally thin. All the intelligence is in:
  - chunker.py  (what code to include)
  - hybrid.py   (which chunks are most relevant)
  - prompt_builder.py (how to present them)

The LLM's job here is just to synthesize a readable answer
from the code we've already retrieved.
"""

import anthropic
from config import (
    ANTHROPIC_API_KEY, LLM_MODEL,
    LLM_MAX_TOKENS, LLM_PROVIDER, OPENAI_API_KEY, GROQ_API_KEY
)
from generator.prompt_builder import SYSTEM_PROMPT


def generate_answer(messages: list[dict]) -> str:
    """
    Send messages to the configured LLM and return the text response.

    Args:
        messages: built by prompt_builder.build_prompt()

    Returns:
        The LLM's answer as a plain string.
    """
    if LLM_PROVIDER == "anthropic":
        return _call_anthropic(messages)
    elif LLM_PROVIDER == "openai":
        return _call_openai(messages)
    elif LLM_PROVIDER == "groq":
        return _call_groq(messages)
    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER}")


def _call_anthropic(messages: list[dict]) -> str:
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    response = client.messages.create(
        model=LLM_MODEL,
        max_tokens=LLM_MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=messages,
    )
    return response.content[0].text


def _call_openai(messages: list[dict]) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=OPENAI_API_KEY)

    # Prepend system message for OpenAI format
    full_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages

    response = client.chat.completions.create(
        model="gpt-4o",
        max_tokens=LLM_MAX_TOKENS,
        messages=full_messages,
    )
    return response.choices[0].message.content

def _call_groq(messages):
    from groq import Groq
    client = Groq(api_key=GROQ_API_KEY)
    full_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
    response = client.chat.completions.create(
        model=LLM_MODEL,
        max_tokens=LLM_MAX_TOKENS,
        messages=full_messages,
    )
    return response.choices[0].message.content
