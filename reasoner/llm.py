"""LLM client. One class, OpenAI-compatible API, so any provider works:
OpenRouter (default), Ollama / LM Studio (local), or OpenAI itself.

Configure with environment variables:
  OPENROUTER_API_KEY  key for OpenRouter (or LLM_API_KEY for any provider)
  LLM_BASE_URL        default https://openrouter.ai/api/v1; Ollama is http://localhost:11434/v1
  LLM_MODEL           default below; any model id the provider serves
  LLM_MAX_TOKENS      cap per call (default 2048); stops reasoning models looping forever
  LLM_REASONING_EFFORT  optional, e.g. "low"; passed to chat templates that support it (Inkling 2, Qwen3)
"""
import json
import os
import re
import time

from openai import APIError, OpenAI, RateLimitError

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "z-ai/glm-5.3:free"


class LLMError(Exception):
    pass


def parse_json(text: str) -> dict:
    """Models often wrap JSON in ```json fences or add a sentence around it.
    Take the outermost {...} and parse that."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)  # reasoning models (Qwen3, DeepSeek-R1)
    if "<|content_text|>" in text:  # Inkling 2 raw output: thinking block, then the answer block
        text = text.rsplit("<|content_text|>", 1)[1]
    text = re.sub(r"<\|[a-z_]+\|>", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"no JSON object in model output: {text[:200]!r}")
    return json.loads(text[start : end + 1])


class LLMClient:
    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None):
        base_url = base_url or os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL)
        api_key = api_key or os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            if "localhost" in base_url or "127.0.0.1" in base_url:
                api_key = "local"  # Ollama / LM Studio ignore the key
            else:
                raise LLMError("Set OPENROUTER_API_KEY (or LLM_API_KEY), or point LLM_BASE_URL at a local server.")
        self.model = model or os.environ.get("LLM_MODEL", DEFAULT_MODEL)
        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=180)
        self.max_tokens = int(os.environ.get("LLM_MAX_TOKENS", "4096"))
        effort = os.environ.get("LLM_REASONING_EFFORT")
        self.extra_body = {"chat_template_kwargs": {"reasoning_effort": effort}} if effort else None

    def chat_json(self, system: str, user: str, attempts: int = 3) -> dict:
        """One chat call that must return a JSON object.
        Retries on rate limits (free tiers hit them) and on unparseable output."""
        last_error = None
        for attempt in range(attempts):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=0,
                    max_tokens=self.max_tokens,
                    extra_body=self.extra_body,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                )
                return parse_json(response.choices[0].message.content or "")
            except RateLimitError as e:
                last_error = e
                time.sleep(10 * (attempt + 1))
            except (ValueError, json.JSONDecodeError) as e:
                last_error = e
            except APIError as e:
                last_error = e
                time.sleep(2)
        raise LLMError(f"LLM call failed after {attempts} attempts: {last_error}")
