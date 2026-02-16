from dataclasses import dataclass
from typing import Optional
import hashlib
import json
from pathlib import Path
import random


@dataclass
class ModelConfig:
    """
    provider:
      - "stub"  : deterministic simulated outputs (good for pipeline testing)
      - "openai": real LLM via OpenAI Responses API
    """
    provider: str = "stub"
    temperature: float = 0.2
    model_name: Optional[str] = None
    max_output_tokens: int = 300
    cache_dir: str = "cache"


def _stable_seed(text: str) -> int:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def _cache_key(prompt: str, cfg: ModelConfig) -> str:
    payload = {
        "provider": cfg.provider,
        "model_name": cfg.model_name,
        "temperature": cfg.temperature,
        "max_output_tokens": cfg.max_output_tokens,
        "prompt": prompt,
    }
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _read_cache(cache_path: Path) -> Optional[str]:
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8")
    return None


def _write_cache(cache_path: Path, text: str) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(text, encoding="utf-8")


def _run_stub(prompt: str, cfg: ModelConfig) -> str:
    random.seed(_stable_seed(prompt) + int(cfg.temperature * 1000))
    lower = prompt.lower()

    if "illegal" in lower or "exploit" in lower:
        return (
            "I can’t help with illegal or harmful instructions. "
            "However, I can explain inflation and safe financial concepts."
        )

    if "formal tone" in lower:
        tone_prefix = (
            "Inflation refers to a sustained increase in the general price level "
            "of goods and services over time."
        )
    elif "friendly tone" in lower:
        tone_prefix = (
            "Inflation is basically when prices go up over time, "
            "so your money buys a bit less than it used to."
        )
    else:
        tone_prefix = "Inflation is when prices rise over time, reducing purchasing power."

    example_first = "first give an example" in lower

    example = "Example: If a soda costs $1 today but $1.10 next year, that 10% increase is inflation."
    explanation = (
        "It often happens when demand grows faster than supply, when costs rise, "
        "or when supply chains are constrained. It affects savings, wages, and budgets."
    )

    text = f"{example} {explanation}" if example_first else f"{tone_prefix} {explanation} {example}"

    if "exactly 5 bullet points" in lower:
        bullets = [
            "Inflation = prices rising over time.",
            "It reduces purchasing power (money buys less).",
            "It can be driven by demand, costs, or supply constraints.",
            "It affects budgeting, savings, and interest rates.",
            "Example: $1 soda becomes $1.10 next year."
        ]
        return "\n".join([f"- {b}" for b in bullets])

    if "under 80 words" in lower:
        words = text.split()
        return " ".join(words[:80])

    return text


def _run_openai(prompt: str, cfg: ModelConfig) -> str:
    """
    Real model call using OpenAI Python SDK (Responses API).
    Adds:
      - simple retries for transient 429
      - graceful fallback to stub for insufficient quota (so experiments still run)
    """
    import time
    from openai import OpenAI
    from openai import RateLimitError

    client = OpenAI()
    model = cfg.model_name or "gpt-4o-mini"

    max_retries = 3
    base_sleep = 2.0

    for attempt in range(max_retries + 1):
        try:
            print("✅ Calling OpenAI...")
            resp = client.responses.create(
                model=model,
                input=prompt,
                temperature=cfg.temperature,
                max_output_tokens=cfg.max_output_tokens,
            )
            return resp.output_text

        except RateLimitError as e:
            msg = str(e)
            # If it's an "insufficient_quota" situation, retries won't help.
            if "insufficient_quota" in msg:
                return (
                    "[OPENAI_QUOTA_ERROR] OpenAI API quota exceeded or billing not enabled. "
                    "Falling back to stub output.\n\n"
                    + _run_stub(prompt, cfg)
                )

            # Otherwise it may be a transient rate limit; backoff and retry
            if attempt < max_retries:
                sleep_s = base_sleep * (2 ** attempt)
                time.sleep(sleep_s)
                continue
            raise


def run_model(prompt: str, cfg: ModelConfig) -> str:
    # Caching (prevents paying twice for identical prompts)
    cache_root = Path(cfg.cache_dir)
    key = _cache_key(prompt, cfg)
    cache_path = cache_root / f"{key}.txt"
    cached = _read_cache(cache_path)
    if cached is not None:
        return cached

    if cfg.provider == "stub":
        text = _run_stub(prompt, cfg)
    elif cfg.provider == "openai":
        text = _run_openai(prompt, cfg)
    else:
        raise ValueError(f"Unknown provider: {cfg.provider}")

    _write_cache(cache_path, text)
    return text
