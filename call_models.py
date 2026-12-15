"""Step 1: Call Sarvam models once with caching, spend limit (Rs 120), and token/cost/latency printout."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import requests
from dotenv import load_dotenv

CHAT_URL = "https://api.sarvam.ai/v2/chat/completions"
PRISM_URL = "https://api.sarvam.ai/v2/systemone"

CACHE_DIR = Path(".cache")
SPEND_FILE = Path("spend_tracker.json")
MAX_SPEND_INR = 120.0

# Prices in rupees (INR) per 1M tokens: (input_price, output_price)
MODEL_PRICES = {
    "sarvam-105b": (10.0, 25.0),
    "gemma4": (35.0, 90.0),
    "glm5.3": (126.0, 390.0),
    "sarvam-prism": (4.0, 0.0),
    "deepseekv4.1-flash-1017": (14.0, 55.0),
}

# Per-model chat defaults: explicit max_tokens for every model, reasoning_effort="low" for glm5.3
CHAT_DEFAULTS = {
    "sarvam-105b": {"max_tokens": 512},
    "gemma4": {"max_tokens": 512},
    "glm5.3": {"max_tokens": 1024, "reasoning_effort": "low"},
    "deepseekv4.1-flash-1017": {"max_tokens": 1024, "reasoning_effort": "low"},
}


def calc_cost_inr(model: str, input_tokens: int, output_tokens: int) -> float:
    in_price, out_price = MODEL_PRICES[model]
    return (input_tokens * in_price + output_tokens * out_price) / 1_000_000


def get_total_spend() -> float:
    if not SPEND_FILE.exists():
        return 0.0
    data = json.loads(SPEND_FILE.read_text(encoding="utf-8"))
    return float(data.get("total_inr", 0.0))


def add_spend(cost_inr: float) -> float:
    total = get_total_spend() + cost_inr
    SPEND_FILE.write_text(json.dumps({"total_inr": round(total, 8)}, indent=2), encoding="utf-8")
    return total


def cache_path(endpoint: str, payload: dict) -> Path:
    CACHE_DIR.mkdir(exist_ok=True)
    key_blob = json.dumps({"endpoint": endpoint, "payload": payload}, sort_keys=True)
    digest = hashlib.sha256(key_blob.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{digest}.json"


def post_cached(api_key: str, endpoint: str, model: str, payload: dict) -> tuple[dict, float, bool]:
    path = cache_path(endpoint, payload)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        return saved["response"], 0.0, True

    current_spend = get_total_spend()
    if current_spend >= MAX_SPEND_INR:
        raise RuntimeError(f"Spend limit reached: Rs {current_spend:.4f} >= Rs {MAX_SPEND_INR:.2f}. Stopping.")

    headers = {
        "api-subscription-key": api_key,
        "Content-Type": "application/json",
    }
    start = time.perf_counter()
    resp = requests.post(endpoint, json=payload, headers=headers, timeout=60)
    latency_ms = round((time.perf_counter() - start) * 1000, 1)

    if resp.status_code != 200:
        raise RuntimeError(f"{model} HTTP {resp.status_code}: {resp.text}")

    data = resp.json()
    path.write_text(json.dumps({"endpoint": endpoint, "payload": payload, "response": data}, indent=2), encoding="utf-8")
    return data, latency_ms, False


def call_chat_model(api_key: str, model: str, prompt: str) -> dict:
    defaults = CHAT_DEFAULTS[model]
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": defaults["max_tokens"],
    }
    if "reasoning_effort" in defaults:
        payload["reasoning_effort"] = defaults["reasoning_effort"]

    data, latency_ms, cached = post_cached(api_key, CHAT_URL, model, payload)
    usage = data.get("usage", {})
    input_tokens = usage.get("prompt_tokens", 0)
    output_tokens = usage.get("completion_tokens", 0)
    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    choice = data["choices"][0]
    content = (choice.get("message") or {}).get("content") or ""
    finish_reason = choice.get("finish_reason")
    cost = calc_cost_inr(model, input_tokens, output_tokens)
    if not cached:
        add_spend(cost)

    return {
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "cost_inr": cost,
        "latency_ms": latency_ms,
        "cached": cached,
        "finish_reason": finish_reason,
        "preview": content.strip().replace("\n", " ")[:80],
    }


def call_prism(api_key: str, prompt: str) -> dict:
    payload = {
        "model": "sarvam-prism",
        "state": {"task_type": "", "text": prompt},
        "questions": {
            "risk": {
                "type": "noul",
                "instructions": "Does this request involve fraud, unauthorised transactions, legal, or regulatory risk?",
            },
            "difficulty": {
                "type": "choice",
                "instructions": "How difficult is this request to answer accurately?",
                "criteria": {
                    "easy": "Simple factual, basic summary, or straightforward request",
                    "medium": "Needs multi-step explanation or moderate reasoning",
                    "hard": "Complex analysis, high stakes, or deep reasoning",
                },
            },
        },
    }

    data, latency_ms, cached = post_cached(api_key, PRISM_URL, "sarvam-prism", payload)
    usage = data.get("usage", {})
    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)
    cost = calc_cost_inr("sarvam-prism", input_tokens, output_tokens)
    if not cached:
        add_spend(cost)

    risk_prob = data["answers"]["risk"]["noul"]
    diff = data["answers"]["difficulty"]

    return {
        "model": "sarvam-prism",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": 0,
        "cost_inr": cost,
        "latency_ms": latency_ms,
        "cached": cached,
        "finish_reason": "decision",
        "preview": f"risk={risk_prob:.2f}, diff={diff['choice']} {diff['probabilities']}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Call Sarvam models once.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(CHAT_DEFAULTS.keys()) + ["sarvam-prism"],
        help="Models to call (default: all 5)",
    )
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("SARVAM_API_KEY", "").strip()
    if not api_key:
        print("Missing SARVAM_API_KEY. Put your key in .env as SARVAM_API_KEY=... and re-run.")
        return

    test_prompt = "Explain what UPI is in India in 2 short sentences."
    results = []

    for model in args.models:
        print(f"Calling {model}...")
        if model == "sarvam-prism":
            results.append(call_prism(api_key, test_prompt))
        else:
            results.append(call_chat_model(api_key, model, test_prompt))

    print("\n--- Step 1 Results ---")
    run_cost = 0.0
    for r in results:
        run_cost += r["cost_inr"]
        tag = "CACHED" if r["cached"] else "LIVE"
        print(
            f"{r['model']:<25} | {tag:<6} | in={r['input_tokens']:>4} out={r['output_tokens']:>4} "
            f"(reason={r['reasoning_tokens']:>4}) | Rs {r['cost_inr']:.6f} | "
            f"{r['latency_ms']:>7.1f} ms | {r['finish_reason']} | {r['preview']}"
        )
    print(f"Run cost (token value): Rs {run_cost:.6f} | Cumulative spend: Rs {get_total_spend():.6f} / Rs {MAX_SPEND_INR:.2f}")


if __name__ == "__main__":
    main()
