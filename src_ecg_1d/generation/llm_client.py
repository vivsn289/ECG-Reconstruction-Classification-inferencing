# src_ecg_1d/generation/llm_client.py
#
# Layer 4: LLM API wrapper (Anthropic Claude).
#
# - Model pinned in configs/config_1d.LLM_MODEL (claude-opus-5-5). That model
#   rejects temperature / top_p / top_k and always thinks (adaptive); depth
#   is fixed with output_config.effort = LLM_EFFORT. Reproducibility comes
#   from the pinned model + effort + prompt, and from the response cache.
# - The API key is read by the SDK from the ANTHROPIC_API_KEY environment
#   variable. It is never written anywhere.
# - Cache: every response is stored under LLM_CACHE_DIR keyed by the SHA-256
#   of the full request (model, effort, max_tokens, system, user). Re-runs of
#   the same prompt are free and return the identical text.
# - No server-side model fallback: a refused request raises instead of being
#   answered silently by a different model, so every saved output is from
#   the pinned model (checked against response.model).

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

from configs.config_1d import LLM_CACHE_DIR, LLM_EFFORT, LLM_MAX_TOKENS, LLM_MODEL, LLM_PRICE_PER_MTOK


class LLMError(RuntimeError):
    """Refusal, truncation, or a response from an unexpected model."""


@dataclass
class LLMResponse:
    text: str
    model: str
    stop_reason: str
    usage: dict = field(default_factory=dict)       # input/output/cache tokens
    cost_usd: float = 0.0
    request_id: Optional[str] = None
    cached: bool = False
    seconds: float = 0.0
    request_hash: str = ""


def cost_usd(usage: dict, price: dict = LLM_PRICE_PER_MTOK) -> float:
    return (usage.get("input_tokens", 0) * price["input"]
            + usage.get("output_tokens", 0) * price["output"]
            + (usage.get("cache_creation_input_tokens") or 0) * price["cache_write"]
            + (usage.get("cache_read_input_tokens") or 0) * price["cache_read"]) / 1e6


class AnthropicClient:
    def __init__(self, model: str = LLM_MODEL, effort: str = LLM_EFFORT, max_tokens: int = LLM_MAX_TOKENS,
                 cache_dir: Optional[str] = LLM_CACHE_DIR, use_cache: bool = True):
        import anthropic
        self._anthropic = anthropic
        self.client = anthropic.Anthropic()          # ANTHROPIC_API_KEY from the environment
        self.model, self.effort, self.max_tokens, self.cache_dir = model, effort, max_tokens, cache_dir
        self.use_cache = use_cache                   # False: always call the API (the new response is still stored)

    def _request(self, system_prompt: str, user_prompt: str) -> dict:
        return {"model": self.model, "max_tokens": self.max_tokens, "output_config": {"effort": self.effort},
                "system": system_prompt, "messages": [{"role": "user", "content": user_prompt}]}

    def generate(self, system_prompt: str, user_prompt: str, use_cache: Optional[bool] = None) -> LLMResponse:
        use_cache = self.use_cache if use_cache is None else use_cache
        req = self._request(system_prompt, user_prompt)
        h = hashlib.sha256(json.dumps(req, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        path = os.path.join(self.cache_dir, f"{h}.json") if self.cache_dir else None
        if use_cache and path and os.path.exists(path):
            d = json.load(open(path))
            d.update(cached=True)
            return LLMResponse(**d)

        t0 = time.perf_counter()
        msg = self.client.messages.create(**req)
        secs = time.perf_counter() - t0
        if msg.stop_reason == "refusal":
            det = getattr(msg, "stop_details", None)
            raise LLMError(f"model refused (category {getattr(det, 'category', None)}): "
                           f"{getattr(det, 'explanation', '')}")
        if msg.stop_reason == "max_tokens":
            raise LLMError(f"response truncated at max_tokens={self.max_tokens}")
        if not str(msg.model).startswith(self.model):
            raise LLMError(f"response came from {msg.model}, expected {self.model}")
        text = "".join(b.text for b in msg.content if b.type == "text").strip()
        usage = {k: getattr(msg.usage, k, None) for k in
                 ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
        r = LLMResponse(text=text, model=msg.model, stop_reason=msg.stop_reason, usage=usage,
                        cost_usd=cost_usd(usage), request_id=getattr(msg, "_request_id", None),
                        seconds=secs, request_hash=h)
        if path:
            os.makedirs(self.cache_dir, exist_ok=True)
            tmp = path + ".tmp"
            json.dump(asdict(r), open(tmp, "w"), indent=1)
            os.replace(tmp, path)
        return r


def build_llm_client(provider: str = "anthropic", **kwargs) -> AnthropicClient:
    if provider != "anthropic":
        raise ValueError(f"Unsupported LLM provider {provider!r} (only 'anthropic' is wired up)")
    return AnthropicClient(**kwargs)
