# src_ecg_1d/generation/llm_client.py
#
# Layer 4: LLM API wrappers. The provider is a config switch
# (configs/config_1d.LLM_PROVIDER: "gemini" | "anthropic"); both clients
# return the same LLMResponse and share one response cache.
#
# Common rules
# - Keys come from the environment only (GEMINI_API_KEY / ANTHROPIC_API_KEY);
#   nothing here writes them anywhere.
# - Cache: every successful response is stored under LLM_CACHE_DIR, keyed by
#   the SHA-256 of the full request (provider, model, generation settings,
#   system and user prompt). A rerun of the same command replays cached
#   responses for free, so a run stopped by a quota resumes where it stopped.
# - No silent model fallback: a response from any model other than the pinned
#   one raises LLMError, as do refusals / safety blocks and truncation.
#
# Gemini specifics (free tier)
# - temperature 0, seed 0, fixed thinking level and max_output_tokens (thinking
#   tokens count against max_output_tokens).
# - The SDK's own retries are disabled; this client throttles to GEMINI_RPM
#   requests per minute, backs off exponentially on per-minute 429s and 5xx
#   (honouring Google's RetryInfo delay when present), and raises
#   DailyQuotaExceeded on a per-day quota 429 so the caller can stop cleanly.

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

from configs import config_1d as C


class LLMError(RuntimeError):
    """Refusal / safety block, truncation, or a response from an unexpected model."""


class DailyQuotaExceeded(RuntimeError):
    """The provider's per-day request quota is used up. Rerun after the reset;
    completed calls are in the cache."""


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str                  # model id reported by the response
    model_version: str          # pinned version string (Models API) the client verified at start-up
    stop_reason: str
    usage: dict = field(default_factory=dict)
    cost_usd: float = 0.0       # 0 on the Gemini free tier
    request_id: Optional[str] = None
    cached: bool = False
    seconds: float = 0.0
    request_hash: str = ""
    settings: dict = field(default_factory=dict)


class _CachedClient:
    provider = ""

    def __init__(self, cache_dir: Optional[str], use_cache: bool):
        self.cache_dir, self.use_cache = cache_dir, use_cache

    def _key(self, req: dict) -> str:
        return hashlib.sha256(json.dumps({"provider": self.provider, **req}, sort_keys=True,
                                         ensure_ascii=False).encode()).hexdigest()

    def _load(self, h: str) -> Optional[LLMResponse]:
        path = os.path.join(self.cache_dir, f"{h}.json") if self.cache_dir else None
        if path and os.path.exists(path):
            d = json.load(open(path))
            d["cached"] = True
            return LLMResponse(**d)
        return None

    def _store(self, r: LLMResponse) -> None:
        if not self.cache_dir:
            return
        os.makedirs(self.cache_dir, exist_ok=True)
        path = os.path.join(self.cache_dir, f"{r.request_hash}.json")
        json.dump(asdict(r), open(path + ".tmp", "w"), indent=1)
        os.replace(path + ".tmp", path)

    def generate(self, system_prompt: str, user_prompt: str, use_cache: Optional[bool] = None) -> LLMResponse:
        use_cache = self.use_cache if use_cache is None else use_cache
        req = self._request(system_prompt, user_prompt)
        h = self._key(req)
        if use_cache:
            hit = self._load(h)
            if hit is not None:
                return hit
        r = self._call(req)
        r.request_hash = h
        self._store(r)
        self._ledger(r)
        return r

    def _ledger(self, r: LLMResponse) -> None:
        """Append-only record of every NON-cached call (data/cache/llm/calls.jsonl), with the
        Pacific date: Google's daily quotas reset at midnight Pacific time."""
        if not self.cache_dir:
            return
        import datetime
        from zoneinfo import ZoneInfo
        now = datetime.datetime.now(datetime.timezone.utc)
        rec = {"utc": now.isoformat(timespec="seconds"),
               "pacific_date": now.astimezone(ZoneInfo("America/Los_Angeles")).date().isoformat(),
               "provider": r.provider, "model": r.model, "request_hash": r.request_hash}
        with open(os.path.join(self.cache_dir, LEDGER), "a") as f:
            f.write(json.dumps(rec) + "\n")


LEDGER = "calls.jsonl"


def calls_on(pacific_date: str, cache_dir: str = C.LLM_CACHE_DIR) -> int:
    """Non-cached calls logged for one Pacific date (YYYY-MM-DD)."""
    path = os.path.join(cache_dir, LEDGER)
    if not os.path.exists(path):
        return 0
    return sum(1 for line in open(path) if json.loads(line)["pacific_date"] == pacific_date)


# ----------------------------------------------------------------------
# Gemini
# ----------------------------------------------------------------------

def _error_json(e) -> str:
    for attr in ("details", "response_json"):
        v = getattr(e, attr, None)
        if v:
            return json.dumps(v) if not isinstance(v, str) else v
    return str(e)


def classify_429(e) -> dict:
    """Read Google's error details: per-day vs per-minute quota, the quota ids and
    values (when present), and the suggested retry delay."""
    s = _error_json(e)
    quota_ids = re.findall(r'"quotaId"\s*:\s*"([^"]+)"', s)
    values = re.findall(r'"quotaValue"\s*:\s*"?(\d+)"?', s)
    delay = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', s)
    daily = any("PerDay" in q for q in quota_ids) or bool(re.search(r"per[ _-]?day|daily", s, re.I))
    return {"daily": daily, "quota_ids": quota_ids, "quota_values": values,
            "retry_delay_s": float(delay.group(1)) if delay else None}


class GeminiClient(_CachedClient):
    provider = "gemini"

    def __init__(self, model: str = C.GEMINI_MODEL, model_version: str = C.GEMINI_MODEL_VERSION,
                 temperature: float = C.GEMINI_TEMPERATURE, max_output_tokens: int = C.GEMINI_MAX_OUTPUT_TOKENS,
                 thinking_level: str = C.GEMINI_THINKING_LEVEL, seed: int = C.GEMINI_SEED, rpm: float = C.GEMINI_RPM,
                 max_retries: int = C.GEMINI_MAX_RETRIES, backoff_base_s: float = C.GEMINI_BACKOFF_BASE_S,
                 cache_dir: Optional[str] = C.LLM_CACHE_DIR, use_cache: bool = True, verify_version: bool = True):
        super().__init__(cache_dir, use_cache)
        from google import genai
        from google.genai import errors, types
        self._types, self._errors = types, errors
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set in the environment")
        # SDK retries off: throttling / backoff are done here, so a daily-quota 429 is never retried blindly.
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1)))
        self.model, self.model_version = model, model_version
        self.temperature, self.max_output_tokens = temperature, max_output_tokens
        self.thinking_level, self.seed = thinking_level, seed
        self.min_interval = 60.0 / rpm
        self.max_retries, self.backoff_base_s = max_retries, backoff_base_s
        self._last_call = None
        self.quota_events = []          # 429 details seen in this process (quota ids / values)
        if verify_version:
            v = self.client.models.get(model=model).version
            if v != model_version:
                raise LLMError(f"{model} now reports version {v!r}, pinned {model_version!r}: "
                               f"re-check the model before running")

    def settings(self) -> dict:
        return {"model": self.model, "model_version": self.model_version, "temperature": self.temperature,
                "max_output_tokens": self.max_output_tokens, "thinking_level": self.thinking_level,
                "seed": self.seed}

    def _request(self, system_prompt, user_prompt) -> dict:
        return {**self.settings(), "system": system_prompt, "user": user_prompt}

    def _throttle(self):
        if self._last_call is not None:
            wait = self.min_interval - (time.perf_counter() - self._last_call)
            if wait > 0:
                time.sleep(wait)
        self._last_call = time.perf_counter()

    def _call(self, req: dict) -> LLMResponse:
        t = self._types
        cfg = t.GenerateContentConfig(
            system_instruction=req["system"], temperature=self.temperature, seed=self.seed,
            max_output_tokens=self.max_output_tokens, candidate_count=1,
            thinking_config=t.ThinkingConfig(thinking_level=self.thinking_level))
        attempt = 0
        while True:
            self._throttle()
            t0 = time.perf_counter()
            try:
                resp = self.client.models.generate_content(model=self.model, contents=req["user"], config=cfg)
                break
            except self._errors.ClientError as e:
                if e.code != 429:
                    raise
                info = classify_429(e)
                self.quota_events.append(info)
                if info["daily"]:
                    raise DailyQuotaExceeded(f"daily quota exhausted for {self.model} "
                                             f"(quota ids {info['quota_ids']}, values {info['quota_values']}); "
                                             f"it resets at midnight Pacific time") from e
                attempt += 1
                if attempt > self.max_retries:
                    raise
                delay = max(info["retry_delay_s"] or 0.0, self.backoff_base_s * 2 ** (attempt - 1))
                print(f"[gemini] 429 per-minute limit {info['quota_ids'] or ''}; retry {attempt} in {delay:.0f} s",
                      flush=True)
                time.sleep(delay)
            except self._errors.ServerError as e:
                attempt += 1
                if attempt > self.max_retries:
                    raise
                delay = self.backoff_base_s * 2 ** (attempt - 1)
                print(f"[gemini] server error {e.code}; retry {attempt} in {delay:.0f} s", flush=True)
                time.sleep(delay)
        secs = time.perf_counter() - t0

        if resp.prompt_feedback and resp.prompt_feedback.block_reason:
            raise LLMError(f"prompt blocked: {resp.prompt_feedback.block_reason}")
        if not resp.candidates:
            raise LLMError("no candidates returned")
        fr = resp.candidates[0].finish_reason
        fr_name = getattr(fr, "name", str(fr))
        if fr_name == "MAX_TOKENS":
            raise LLMError(f"response truncated at max_output_tokens={self.max_output_tokens} "
                           f"(thinking tokens count against it)")
        if fr_name != "STOP":
            raise LLMError(f"generation stopped: {fr_name}")
        got = (resp.model_version or "").removeprefix("models/")
        if got != self.model:
            raise LLMError(f"response came from {got!r}, pinned {self.model!r} (no silent fallback)")
        u = resp.usage_metadata
        usage = {"input_tokens": u.prompt_token_count, "output_tokens": u.candidates_token_count,
                 "thinking_tokens": u.thoughts_token_count, "total_tokens": u.total_token_count}
        return LLMResponse(text=(resp.text or "").strip(), provider=self.provider, model=got,
                           model_version=self.model_version, stop_reason=fr_name, usage=usage, cost_usd=0.0,
                           request_id=resp.response_id, seconds=secs, settings=self.settings())


# ----------------------------------------------------------------------
# Anthropic
# ----------------------------------------------------------------------

def anthropic_cost_usd(usage: dict, price: dict = C.ANTHROPIC_PRICE_PER_MTOK) -> float:
    return (usage.get("input_tokens", 0) * price["input"] + usage.get("output_tokens", 0) * price["output"]
            + (usage.get("cache_creation_input_tokens") or 0) * price["cache_write"]
            + (usage.get("cache_read_input_tokens") or 0) * price["cache_read"]) / 1e6


class AnthropicClient(_CachedClient):
    """claude-opus-5-5: no temperature (rejected by the model); depth fixed by effort."""
    provider = "anthropic"

    def __init__(self, model: str = C.ANTHROPIC_MODEL, effort: str = C.ANTHROPIC_EFFORT,
                 max_tokens: int = C.ANTHROPIC_MAX_TOKENS, cache_dir: Optional[str] = C.LLM_CACHE_DIR,
                 use_cache: bool = True):
        super().__init__(cache_dir, use_cache)
        import anthropic
        self.client = anthropic.Anthropic()          # ANTHROPIC_API_KEY from the environment
        self.model, self.effort, self.max_tokens = model, effort, max_tokens
        self.model_version = model
        self.quota_events = []

    def settings(self) -> dict:
        return {"model": self.model, "effort": self.effort, "max_tokens": self.max_tokens}

    def _request(self, system_prompt, user_prompt) -> dict:
        return {"model": self.model, "max_tokens": self.max_tokens, "output_config": {"effort": self.effort},
                "system": system_prompt, "messages": [{"role": "user", "content": user_prompt}]}

    def _call(self, req: dict) -> LLMResponse:
        t0 = time.perf_counter()
        msg = self.client.messages.create(**req)
        secs = time.perf_counter() - t0
        if msg.stop_reason == "refusal":
            raise LLMError(f"model refused: {getattr(msg, 'stop_details', None)}")
        if msg.stop_reason == "max_tokens":
            raise LLMError(f"response truncated at max_tokens={self.max_tokens}")
        if msg.model != self.model:
            raise LLMError(f"response came from {msg.model}, expected {self.model}")
        usage = {k: getattr(msg.usage, k, None) for k in
                 ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
        return LLMResponse(text="".join(b.text for b in msg.content if b.type == "text").strip(),
                           provider=self.provider, model=msg.model, model_version=self.model, stop_reason=msg.stop_reason,
                           usage=usage, cost_usd=anthropic_cost_usd(usage), request_id=getattr(msg, "_request_id", None),
                           seconds=secs, settings=self.settings())


# Local Hugging Face model
# ----------------------------------------------------------------------

class LocalHFClient(_CachedClient):
    """A local instruct model via transformers: greedy decoding (do_sample=False), a fixed
    max_new_tokens, the model's own chat template, weights pinned by revision. A response that
    hits max_new_tokens is kept (stop_reason "max_new_tokens") rather than raised: the budget is
    part of the protocol. Local calls are not written to the quota ledger."""
    provider = "local_hf"

    def __init__(self, model: str = C.LOCAL_LLM_MODEL, revision: str = C.LOCAL_LLM_REVISION,
                 quant: str = C.LOCAL_LLM_QUANT, max_new_tokens: int = C.LOCAL_LLM_MAX_NEW_TOKENS,
                 cache_dir: Optional[str] = C.LLM_CACHE_DIR, use_cache: bool = True):
        super().__init__(cache_dir, use_cache)
        self.model, self.revision, self.quant, self.max_new_tokens = model, revision, quant, max_new_tokens
        self.model_version = f"{model}@{revision}"
        self._tok = self._lm = None

    def settings(self) -> dict:
        return {"model": self.model, "revision": self.revision, "quant": self.quant,
                "max_new_tokens": self.max_new_tokens, "decoding": "greedy"}

    def _load_model(self):
        if self._lm is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self._tok = AutoTokenizer.from_pretrained(self.model, revision=self.revision)
        kw = {"revision": self.revision, "device_map": "cuda:0"}
        if self.quant == "4bit":
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.float16)
        else:
            kw["dtype"] = torch.float16
        self._lm = AutoModelForCausalLM.from_pretrained(self.model, **kw).eval()

    def _request(self, system_prompt, user_prompt) -> dict:
        return {**self.settings(), "messages": [{"role": "system", "content": system_prompt},
                                                {"role": "user", "content": user_prompt}]}

    def _call(self, req: dict) -> LLMResponse:
        import torch
        self._load_model()
        ids = self._tok.apply_chat_template(req["messages"], add_generation_prompt=True, return_tensors="pt",
                                            return_dict=True).to(self._lm.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self._lm.generate(**ids, do_sample=False, temperature=None, top_p=None, top_k=None,
                                    max_new_tokens=self.max_new_tokens, pad_token_id=self._tok.eos_token_id)
        torch.cuda.synchronize()
        secs = time.perf_counter() - t0
        new = out[0, ids["input_ids"].shape[1]:]
        n_out = int(new.shape[0])
        hit_eos = n_out > 0 and int(new[-1]) in {self._tok.eos_token_id, *(self._lm.generation_config.eos_token_id
                                                                          if isinstance(self._lm.generation_config.eos_token_id, list)
                                                                          else [self._lm.generation_config.eos_token_id])}
        return LLMResponse(text=self._tok.decode(new, skip_special_tokens=True).strip(), provider=self.provider,
                           model=self.model, model_version=self.model_version,
                           stop_reason="eos" if hit_eos or n_out < self.max_new_tokens else "max_new_tokens",
                           usage={"input_tokens": int(ids["input_ids"].shape[1]), "output_tokens": n_out},
                           seconds=secs, settings=self.settings())

    def _ledger(self, r: LLMResponse) -> None:
        return


def build_llm_client(provider: str = C.LLM_PROVIDER, **kwargs):
    if provider == "local_hf":
        return LocalHFClient(**kwargs)
    if provider == "gemini":
        return GeminiClient(**kwargs)
    if provider == "anthropic":
        return AnthropicClient(**kwargs)
    raise ValueError(f"Unknown LLM provider {provider!r}")
