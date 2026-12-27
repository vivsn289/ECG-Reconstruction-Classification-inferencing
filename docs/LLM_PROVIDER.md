# LLM provider for the RAG pipeline

Switch: `configs/config_1d.LLM_PROVIDER` (`"gemini"` or `"anthropic"`). Both clients live in
`src_ecg_1d/generation/llm_client.py` and return the same `LLMResponse`.

## Current choice: Gemini API, free tier

- Model `gemini-3.6-flash`, version string `3.6-flash-07-2026` (Models API), SDK `google-genai==3.12.0`.
  Chosen 2026-12-27 from the models the key can access (`results_term/llm_check/models_available.json`):
  it is listed as **Stable** on Google's models page. `gemini-2.5-flash` was rejected because Google
  marks it deprecated and routes its requests to `gemini-3.5-flash-lite`, i.e. a silent model change.
- Settings (fixed): temperature 0.0, seed 0, thinking level `medium`, max_output_tokens 16384
  (thinking tokens count against this limit).
- No silent fallback: the client checks the pinned version string at start-up and the model id of
  every response, and raises `LLMError` on a mismatch, a safety block or truncation.
- Rate limits are per Google Cloud project and are shown only in Google AI Studio
  (https://aistudio.google.com/rate-limit); the API does not report them. The client throttles to
  `GEMINI_RPM` = 4 requests per minute, backs off exponentially on per-minute 429s (honouring
  Google's `retryDelay`), and stops cleanly on a per-day 429 (`DailyQuotaExceeded`). Daily quotas
  reset at midnight Pacific time. Rerunning the same command resumes: completed calls are served
  from the response cache `data/cache/llm/` (keyed by the SHA-256 of the full request).
- The key is read from `GEMINI_API_KEY` in the environment only; it is never written to a file.

## Data use on the free tier

**Google may use prompts and responses sent through the free tier of the Gemini API to improve its
products** (Gemini API additional terms; human reviewers may read them). Only public, de-identified
data may be sent. PTB-XL is public and de-identified (Wagner et al., Sci Data 2020; PhysioNet,
CC BY 4.0), and the prompts contain only derived numbers, the model's outputs and textbook passages,
so this is acceptable for this project. Do not send any non-public ECG data through this provider.

## Anthropic (kept, not active)

`claude-opus-5-5`, effort `medium`; rejects temperature. Needs `ANTHROPIC_API_KEY`.
