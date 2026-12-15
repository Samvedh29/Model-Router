"""Step 6: Sarvam Prism decision routing (risk + difficulty) and tuning check."""

import json
import os
import time
import requests
from dotenv import load_dotenv

from call_models import (
    MAX_SPEND_INR,
    PRISM_URL,
    add_spend,
    cache_path,
    calc_cost_inr,
    get_total_spend,
)
from test_sets import get_tuning_prompts
from rules import CONFIG, apply_rules


def build_prism_payload(text: str, task_type: str, include_difficulty: bool) -> dict:
    questions: dict = {
        "risk": {
            "type": "noul",
            "instructions": (
                "Does this user request involve fraud, theft, unauthorised transactions, "
                "impersonation, legal liability, or regulatory compliance risk?"
            ),
            "criteria": {
                "true": (
                    "The request involves fraud, theft, unauthorised account or wallet activity, "
                    "forgery, extortion, legal disputes, or regulatory compliance/violations."
                ),
                "false": (
                    "The request is a benign everyday, business, math, logic, summarization, "
                    "classification, or extraction task with no fraud, legal, or regulatory risk."
                ),
            },
        }
    }

    if include_difficulty:
        questions["difficulty"] = {
            "type": "choice",
            "instructions": (
                "How hard is this request for a lightweight non-reasoning model to answer "
                "accurately on the first try?"
            ),
            "criteria": {
                "easy": (
                    "Simple factual Q&A, short 1-2 sentence explanation, straightforward "
                    "classification, or simple JSON extraction."
                ),
                "medium": (
                    "Multi-point advice, operational comparisons, pros-and-cons summaries, "
                    "or straightforward single-formula business calculations."
                ),
                "hard": (
                    "Multi-constraint logic or scheduling puzzles, multi-hop deduction traps, "
                    "deep distributed/financial architecture design, or complex system trade-offs."
                ),
            },
        }

    return {
        "model": "sarvam-prism",
        "state": {"task_type": task_type or "", "text": text},
        "questions": questions,
    }


def call_prism_api(
    api_key: str,
    text: str,
    task_type: str,
    include_difficulty: bool,
    use_cache: bool = True,
) -> dict:
    """Call POST /v2/systemone with optional disk caching and Rs 120 spend guard."""
    payload = build_prism_payload(text, task_type, include_difficulty)
    path = cache_path(PRISM_URL, payload)

    if use_cache and path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        data = saved["response"]
        latency_ms = 0.0
        cached = True
    else:
        current_spend = get_total_spend()
        if current_spend >= MAX_SPEND_INR:
            raise RuntimeError(f"Spend limit reached: Rs {current_spend:.4f} >= Rs {MAX_SPEND_INR:.2f}.")

        headers = {
            "api-subscription-key": api_key,
            "Content-Type": "application/json",
        }
        start = time.perf_counter()
        resp = requests.post(PRISM_URL, json=payload, headers=headers, timeout=60)
        latency_ms = round((time.perf_counter() - start) * 1000, 1)

        if resp.status_code == 402:
            raise RuntimeError(f"Out of credits (HTTP 402): {resp.text}")
        if resp.status_code != 200:
            raise RuntimeError(f"sarvam-prism HTTP {resp.status_code}: {resp.text}")

        data = resp.json()
        if use_cache:
            path.write_text(
                json.dumps({"endpoint": PRISM_URL, "payload": payload, "response": data}, indent=2),
                encoding="utf-8",
            )
        cached = False

    usage = data.get("usage", {})
    input_tokens = int(usage.get("input_tokens", 0))
    output_tokens = int(usage.get("output_tokens", 0))
    cost_inr = calc_cost_inr("sarvam-prism", input_tokens, output_tokens)
    if not cached:
        add_spend(cost_inr)

    answers = data["answers"]
    probs = {"risk": round(float(answers["risk"]["noul"]), 4)}
    if "difficulty" in answers:
        for k, v in answers["difficulty"]["probabilities"].items():
            probs[k] = round(float(v), 4)

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_inr": cost_inr,
        "latency_ms": latency_ms,
        "cached": cached,
        "probabilities": probs,
    }


def route_request(
    api_key: str,
    text: str,
    task_type: str = "",
    requested_model: str = "auto",
    use_cache: bool = True,
    prism_fn=call_prism_api,
) -> dict:
    """Route one request: rules -> Prism -> tier/model decision."""
    rule_res = apply_rules(text, task_type=task_type, requested_model=requested_model)
    if rule_res["decision"] in {"explicit", "frontier"}:
        return {
            "tier": rule_res["tier"],
            "model": rule_res["model"],
            "reason": rule_res["reason"],
            "prism_result": None,
        }

    norm_task = rule_res["task_type"]
    is_cheap_task = norm_task in CONFIG["cheap_task_types"]

    try:
        prism_res = prism_fn(
            api_key,
            text,
            norm_task,
            include_difficulty=not is_cheap_task,
            use_cache=use_cache,
        )
    except RuntimeError as exc:
        # Out-of-credits or spend limit must stop immediately; other Prism failures fall back to middle
        if "Out of credits" in str(exc) or "Spend limit reached" in str(exc):
            raise
        return {
            "tier": "middle",
            "model": CONFIG["models"]["middle"]["id"],
            "reason": f"prism_fallback:{exc}",
            "prism_result": None,
        }
    except Exception as exc:
        return {
            "tier": "middle",
            "model": CONFIG["models"]["middle"]["id"],
            "reason": f"prism_fallback:{exc}",
            "prism_result": None,
        }

    probs = prism_res["probabilities"]
    thresholds = CONFIG["thresholds"]

    if probs["risk"] >= thresholds["risk"]:
        tier, reason = "frontier", "prism_risk"
    elif is_cheap_task:
        tier, reason = "cheap", "task_type"
    elif probs.get("hard", 0.0) >= thresholds["hard"]:
        tier, reason = "frontier", "prism_difficulty"
    elif probs.get("easy", 0.0) >= thresholds["easy"]:
        tier, reason = "cheap", "prism_difficulty"
    else:
        tier, reason = "middle", "prism_difficulty"

    return {
        "tier": tier,
        "model": CONFIG["models"][tier]["id"],
        "reason": reason,
        "prism_result": prism_res,
    }


def main() -> None:
    load_dotenv()
    api_key = os.getenv("SARVAM_API_KEY", "").strip()
    if not api_key:
        print("Missing SARVAM_API_KEY in .env.")
        return

    # Test Prism failure fallback -> middle (gemma4) offline
    def failing_prism(*_args, **_kwargs):
        raise ConnectionError("Simulated Prism timeout")

    fallback_res = route_request(api_key, "Compare two laptops", prism_fn=failing_prism)
    assert fallback_res["tier"] == "middle" and fallback_res["model"] == "gemma4"
    assert fallback_res["reason"].startswith("prism_fallback:")

    # Run routing across all 15 tuning prompts
    tuning = get_tuning_prompts()
    matches = 0
    prism_cost = 0.0
    print("--- Step 6 Routing on 15 Tuning Prompts ---")
    for p in tuning:
        res = route_request(api_key, p["text"], task_type=p["task_type"])
        ok = res["tier"] == p["expected_tier"]
        matches += int(ok)
        probs_str = ""
        if res["prism_result"]:
            prism_cost += res["prism_result"]["cost_inr"]
            probs_str = json.dumps(res["prism_result"]["probabilities"])
        flag = "OK" if ok else f"MISS(exp={p['expected_tier']})"
        print(
            f"{p['id']} | {p['language']:<8} | task={p['task_type'] or '<blank>':<14} | "
            f"route={res['tier']:<8} ({res['model']:<11}) | {res['reason']:<23} | "
            f"{flag:<18} | probs={probs_str}"
        )

    print(f"\nTuning tier match: {matches}/{len(tuning)} | Total Prism cost: Rs {prism_cost:.6f}")
    print(f"Cumulative API spend: Rs {get_total_spend():.4f} / Rs {MAX_SPEND_INR:.2f}")


if __name__ == "__main__":
    main()
