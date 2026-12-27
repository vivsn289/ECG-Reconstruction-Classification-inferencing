# scripts/check_llm.py
#
# Step 1 of Prompt 5: confirm the configured LLM works with the installed SDK.
#   - lists the models the key can access (free metadata call) and saves the list;
#   - checks the pinned model's version string;
#   - makes ONE tiny generation call with the pipeline's exact settings
#     (through the pipeline client: throttle, no fallback, model check).
# Keys are read from the environment only. Writes results_term/llm_check/.
#
#   python -m scripts.check_llm --seed 0

import argparse
import dataclasses
import json
import os
import sys

from configs.config_1d import LLM_MODEL, LLM_MODEL_VERSION, LLM_PROVIDER
from src_ecg_1d.generation.llm_client import build_llm_client
from src_ecg_1d.utils.run_logging import save_run_config

OUT = os.path.join("results_term", "llm_check")


def list_models():
    if LLM_PROVIDER == "gemini":
        from google import genai
        c = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        return [{"name": m.name, "version": m.version, "display_name": m.display_name,
                 "description": m.description, "input_token_limit": m.input_token_limit,
                 "output_token_limit": m.output_token_limit, "thinking": m.thinking}
                for m in c.models.list() if "generateContent" in (m.supported_actions or [])]
    import anthropic
    return [{"name": m.id, "display_name": m.display_name} for m in anthropic.Anthropic().models.list()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0, help="unused; run convention")
    args = ap.parse_args(argv)
    models = list_models()
    client = build_llm_client(use_cache=False)        # also verifies the pinned version string
    r = client.generate("You are a test endpoint.", "Reply with the single word: ok")
    res = {"provider": LLM_PROVIDER, "model": LLM_MODEL, "model_version": LLM_MODEL_VERSION,
           "settings": client.settings(), "response": dataclasses.asdict(r),
           "sdk": {"google-genai": _ver("google.genai"), "anthropic": _ver("anthropic")},
           "n_models_listed": len(models)}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "check.json"), "w"), indent=2)
    json.dump(models, open(os.path.join(OUT, "models_available.json"), "w"), indent=2)
    save_run_config(OUT, vars(args), {"llm_provider": LLM_PROVIDER, "llm_model": LLM_MODEL,
                                      "llm_model_version": LLM_MODEL_VERSION})
    print(json.dumps(res, indent=2))
    if r.text.strip().lower().rstrip(".") != "ok":
        sys.exit(f"unexpected reply {r.text!r}")


def _ver(mod):
    try:
        return __import__(mod, fromlist=["__version__"]).__version__
    except Exception:                                      # noqa: BLE001
        return None


if __name__ == "__main__":
    main()
