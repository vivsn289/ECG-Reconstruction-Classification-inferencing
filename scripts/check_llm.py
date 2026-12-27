# scripts/check_llm.py
#
# Step 1 of Prompt 5: confirm that configs/config_1d.LLM_MODEL works with the
# installed anthropic SDK, with the exact request shape the pipeline uses
# (output_config.effort, no temperature), via one tiny call.
# The API key is read by the SDK from ANTHROPIC_API_KEY; it is never written.
# Writes results_term/llm_check/{check.json, run_config.json}.
#
#   python -m scripts.check_llm --seed 0

import argparse
import json
import os
import sys
import time

from configs.config_1d import LLM_EFFORT, LLM_MODEL
from src_ecg_1d.generation.llm_client import cost_usd
from src_ecg_1d.utils.run_logging import save_run_config

OUT = os.path.join("results_term", "llm_check")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0, help="unused; run convention")
    args = ap.parse_args(argv)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set in this shell's environment.")
    import anthropic
    client = anthropic.Anthropic()
    info = client.models.retrieve(LLM_MODEL)            # free: confirms the ID exists for this key
    t0 = time.perf_counter()
    msg = client.messages.create(model=LLM_MODEL, max_tokens=64, output_config={"effort": "low"},
                                 messages=[{"role": "user", "content": "Reply with the single word: ok"}])
    secs = time.perf_counter() - t0
    usage = {k: getattr(msg.usage, k, None) for k in ("input_tokens", "output_tokens",
                                                      "cache_creation_input_tokens", "cache_read_input_tokens")}
    res = {"configured_model": LLM_MODEL, "configured_effort": LLM_EFFORT,
           "models_api": {"id": info.id, "display_name": getattr(info, "display_name", None),
                          "max_input_tokens": getattr(info, "max_input_tokens", None),
                          "max_tokens": getattr(info, "max_tokens", None)},
           "response_model": msg.model, "stop_reason": msg.stop_reason,
           "text": "".join(b.text for b in msg.content if b.type == "text"),
           "usage": usage, "cost_usd": cost_usd(usage), "seconds": secs,
           "request_id": getattr(msg, "_request_id", None), "anthropic_sdk": anthropic.__version__}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "check.json"), "w"), indent=2)
    save_run_config(OUT, vars(args), {"llm_model": LLM_MODEL})
    print(json.dumps(res, indent=2))
    if msg.model != LLM_MODEL or msg.stop_reason != "end_turn":
        sys.exit("unexpected response model or stop reason")


if __name__ == "__main__":
    main()
