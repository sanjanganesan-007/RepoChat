"""The language models RepoChat can use to write answers.

Every provider is just a function with the same shape:

    ask(system: str, user: str) -> str

`system` holds the rules, `user` holds the sources + question, and the
return value is the answer text. answer.py doesn't care which provider it
gets, so adding another one (Groq, Ollama, ...) means writing one more
function here and adding it to PROVIDERS at the bottom.

Providers:
  gemini (default)  Google's Gemini API. Has a free tier. Key from
                    https://aistudio.google.com/apikey, set as GEMINI_API_KEY.
                    Called over plain HTTPS with Python's built-in urllib,
                    so it needs no extra package.
  claude            Anthropic's Claude API. Paid. Needs `pip install anthropic`
                    and `ant auth login` or ANTHROPIC_API_KEY.

Free tiers may use what you send to improve the provider's products, so
don't send private code through one.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

MAX_OUTPUT_TOKENS = 16000  # room for the answer (and any model thinking)


class LLMError(RuntimeError):
    """A provider failed in a way the user can fix (key, quota, model name)."""


# --- Gemini ------------------------------------------------------------------

# Google renames Flash models often. Override without editing code:
#   set REPOCHAT_GEMINI_MODEL=gemini-...      (Windows cmd)
#   export REPOCHAT_GEMINI_MODEL=gemini-...   (macOS / Linux)
GEMINI_MODEL = os.environ.get("REPOCHAT_GEMINI_MODEL", "gemini-3.6-flash")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def ask_gemini(system: str, user: str) -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise LLMError(
            "No Gemini key. Create a free one at https://aistudio.google.com/apikey, "
            "then set GEMINI_API_KEY (Windows cmd: set GEMINI_API_KEY=...)."
        )

    # The request body: rules go in system_instruction, the sources +
    # question go in one user message.
    body = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"maxOutputTokens": MAX_OUTPUT_TOKENS},
    }
    request = urllib.request.Request(
        GEMINI_URL.format(model=GEMINI_MODEL),
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise LLMError(_explain_gemini_error(e)) from None
    except urllib.error.URLError as e:
        raise LLMError(f"Could not reach Gemini: {e.reason}") from None

    return _gemini_text(data)


def _gemini_text(data: dict) -> str:
    """Pull the answer text out of a Gemini response."""
    candidates = data.get("candidates") or []
    if not candidates:
        reason = data.get("promptFeedback", {}).get("blockReason", "unknown reason")
        return f"Gemini returned no answer (blocked: {reason})."
    cand = candidates[0]
    # Parts marked "thought" are the model's reasoning, not the answer.
    parts = cand.get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    finish = cand.get("finishReason", "STOP")
    if finish == "MAX_TOKENS":
        text += "\n\n[answer cut off: hit MAX_OUTPUT_TOKENS]"
    elif finish not in ("STOP", "FINISH_REASON_UNSPECIFIED") and not text:
        text = f"Gemini stopped without an answer (finishReason: {finish})."
    return text


def _explain_gemini_error(e: urllib.error.HTTPError) -> str:
    """Turn an HTTP error into a message that says what to do."""
    try:
        detail = json.loads(e.read().decode("utf-8")).get("error", {}).get("message", "")
    except Exception:
        detail = ""
    hints = {
        400: "The request was rejected. If it mentions the API key, check GEMINI_API_KEY.",
        403: "The key was refused. Check GEMINI_API_KEY is copied correctly.",
        404: f"Model '{GEMINI_MODEL}' not found. Pick a current Flash model in AI Studio "
        "and set REPOCHAT_GEMINI_MODEL to its name.",
        429: "Free-tier limit reached. Wait a minute (or until tomorrow for the daily limit).",
    }
    hint = hints.get(e.code, "Gemini returned an error.")
    return f"Gemini HTTP {e.code}: {hint}" + (f"\n  Details: {detail}" if detail else "")


# --- Claude ------------------------------------------------------------------

CLAUDE_MODEL = "claude-opus-5-6"


def ask_claude(system: str, user: str) -> str:
    try:
        import anthropic  # optional: only needed for this provider
    except ImportError:
        raise LLMError("Claude needs the SDK: pip install anthropic") from None

    client = anthropic.Anthropic()  # reads `ant auth login` or ANTHROPIC_API_KEY
    response = client.beta.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=MAX_OUTPUT_TOKENS,
        system=system,
        messages=[{"role": "user", "content": user}],
        # Medium effort is plenty for "read 5 snippets and explain".
        output_config={"effort": "medium"},
        # If a safety filter wrongly declines (rare for code questions), the
        # API retries on a fallback model inside the same call.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        return "Claude declined to answer this question."
    # The response can hold thinking blocks too; we only want the text.
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    if response.stop_reason == "max_tokens":
        text += "\n\n[answer cut off: hit MAX_OUTPUT_TOKENS]"
    return text


# Name -> function. The CLI's --provider flag picks from these keys.
PROVIDERS = {"gemini": ask_gemini, "claude": ask_claude}
DEFAULT_PROVIDER = "gemini"
