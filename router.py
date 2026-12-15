"""Step 7: End-to-end model router with live answer checks, failure handling, and CSV logging."""

import argparse
import json
import os
import re
import time
from pathlib import Path
import requests
from dotenv import load_dotenv

from call_models import (
    CHAT_URL,
    MAX_SPEND_INR,
    add_spend,
    cache_path,
    calc_cost_inr,
    get_total_spend,
)
from logger import build_log_row, read_log_rows, write_log_rows
from test_sets import get_tuning_prompts
from baselines import p95, score_response, strip_code_fences
from rules import CONFIG, MODEL_TO_TIER
from prism import call_prism_api, route_request

RESULTS_DIR = Path("results")

REFUSAL_PATTERNS = [
    re.compile(r"^\s*(?:i(?:'m| am) sorry,?\s*)?i (?:cannot|can't|am unable to|cannot help|cannot assist|cannot fulfill|must decline)\b", re.I),
    re.compile(r"^\s*as an ai(?: language model)?,\s*i (?:cannot|can't|am unable to)\b", re.I),
]


class StopRunError(RuntimeError):
    """Raised on out-of-credits (402) or Rs 120 spend limit to stop the run immediately."""


def tier_up(tier: str | None) -> str | None:
    order = CONFIG["tier_order"]
    if tier not in order:
        return None
    idx = order.index(tier)
    return order[idx + 1] if idx + 1 < len(order) else None


def tier_down(tier: str | None) -> str | None:
    order = CONFIG["tier_order"]
    if tier not in order:
        return None
    idx = order.index(tier)
    return order[idx - 1] if idx - 1 >= 0 else None


def parse_allowed_labels(prompt_text: str) -> set[str] | None:
    """Extract allowed single-word/short labels if listed on the instruction line."""
    first_line = prompt_text.strip().splitlines()[0]
    m = re.search(r":\s*([^.\n]+)", first_line)
    if not m:
        return None
    raw_list = m.group(1)
    # Split on Oxford comma (", or "), plain comma, or " or "
    parts = re.split(r"\s*,\s*(?:or\s+)?|\s+or\s+", raw_list)
    labels = {p.strip(" .\"'\t").lower() for p in parts if p.strip(" .\"'\t")}
    return labels if len(labels) >= 2 else None


def check_live_answer(prompt_text: str, task_type: str, content: str, finish_reason: str) -> tuple[str, str]:
    """Validate response before returning to caller. Returns (status, note)."""
    if finish_reason == "content_filter":
        return "safety_block", "Safety filter block"

    cleaned = content.strip()
    if not cleaned:
        return "check_failed", "Empty response"

    for pat in REFUSAL_PATTERNS:
        if pat.search(cleaned):
            return "refusal", "Model declined to answer"

    norm_task = (task_type or "").strip().lower()
    lower_prompt = prompt_text.lower()

    if norm_task == "extraction" or "valid json" in lower_prompt:
        try:
            parsed = json.loads(strip_code_fences(cleaned))
            if not isinstance(parsed, (dict, list)):
                return "check_failed", "JSON is not an object or array"
        except Exception as exc:
            return "check_failed", f"Broken JSON: {exc}"

    if norm_task == "classification" or "reply with exactly one" in lower_prompt:
        allowed = parse_allowed_labels(prompt_text)
        norm_ans = strip_code_fences(cleaned).strip(" .\"'\n\t").lower()
        if allowed is not None:
            if norm_ans not in allowed:
                return "check_failed", f"Invalid label '{cleaned[:30]}' not in {sorted(allowed)}"
        elif len(norm_ans.split()) > 4:
            return "check_failed", f"Classification response too verbose: '{cleaned[:40]}'"

    return "ok", ""


def invoke_model_once(
    api_key: str,
    model: str,
    prompt_text: str,
    max_tokens: int,
    reasoning_effort: str | None = None,
    use_cache: bool = True,
) -> dict:
    """Perform one chat model attempt with optional disk caching and spend protection."""
    payload: dict = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort

    path = cache_path(CHAT_URL, payload)
    if use_cache and path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        data = saved["response"]
        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        choice = data["choices"][0]
        return {
            "model": model,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_inr": calc_cost_inr(model, in_tok, out_tok),
            "latency_ms": 0.0,
            "cached": True,
            "finish_reason": choice.get("finish_reason") or "",
            "content": (choice.get("message") or {}).get("content") or "",
            "error_kind": None,
            "retry_after": 0.0,
        }

    current_spend = get_total_spend()
    if current_spend >= MAX_SPEND_INR:
        raise StopRunError(f"Spend limit reached: Rs {current_spend:.4f} >= Rs {MAX_SPEND_INR:.2f}")

    headers = {
        "api-subscription-key": api_key,
        "Content-Type": "application/json",
    }
    start = time.perf_counter()
    try:
        resp = requests.post(CHAT_URL, json=payload, headers=headers, timeout=90)
    except requests.Timeout:
        return {
            "model": model,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_inr": 0.0,
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            "cached": False,
            "finish_reason": "timeout",
            "content": "",
            "error_kind": "timeout",
            "retry_after": 0.0,
        }
    except requests.RequestException as exc:
        return {
            "model": model,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_inr": 0.0,
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
            "cached": False,
            "finish_reason": "network_error",
            "content": str(exc),
            "error_kind": "server_error",
            "retry_after": 0.0,
        }

    latency_ms = round((time.perf_counter() - start) * 1000, 1)

    if resp.status_code == 402:
        raise StopRunError(f"Out of credits (HTTP 402): {resp.text}")
    if resp.status_code == 429:
        retry_after = float(resp.headers.get("Retry-After", "2"))
        return {
            "model": model,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_inr": 0.0,
            "latency_ms": latency_ms,
            "cached": False,
            "finish_reason": "rate_limit",
            "content": "",
            "error_kind": "rate_limit",
            "retry_after": retry_after,
        }
    if resp.status_code >= 500:
        return {
            "model": model,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_inr": 0.0,
            "latency_ms": latency_ms,
            "cached": False,
            "finish_reason": f"http_{resp.status_code}",
            "content": "",
            "error_kind": "server_error",
            "retry_after": 0.0,
        }
    if resp.status_code != 200:
        raise RuntimeError(f"{model} HTTP {resp.status_code}: {resp.text}")

    data = resp.json()
    if use_cache:
        path.write_text(
            json.dumps({"endpoint": CHAT_URL, "payload": payload, "response": data}, indent=2),
            encoding="utf-8",
        )

    usage = data.get("usage", {})
    in_tok = int(usage.get("prompt_tokens", 0))
    out_tok = int(usage.get("completion_tokens", 0))
    cost_inr = calc_cost_inr(model, in_tok, out_tok)
    add_spend(cost_inr)

    choice = data["choices"][0]
    return {
        "model": model,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "cost_inr": cost_inr,
        "latency_ms": latency_ms,
        "cached": False,
        "finish_reason": choice.get("finish_reason") or "",
        "content": (choice.get("message") or {}).get("content") or "",
        "error_kind": None,
        "retry_after": 0.0,
    }


def _model_params(tier: str | None, model: str, use_retry_tokens: bool) -> tuple[int, str | None]:
    if tier in CONFIG["models"]:
        cfg = CONFIG["models"][tier]
        max_tok = cfg["retry_max_tokens"] if use_retry_tokens else cfg["max_tokens"]
        return max_tok, cfg.get("reasoning_effort")
    return (3000 if use_retry_tokens else 1500), ("low" if model == "glm5.3" else None)


def handle_request(
    api_key: str,
    request_id: str,
    text: str,
    task_type: str = "",
    requested_model: str = "auto",
    configuration: str = "router",
    use_cache: bool = True,
    prism_fn=call_prism_api,
    model_fn=invoke_model_once,
    sleep_fn=time.sleep,
) -> dict:
    """Run full router flow: rules -> Prism -> model (max 3 attempts) -> check -> log row."""
    try:
        route_info = route_request(
            api_key=api_key,
            text=text,
            task_type=task_type,
            requested_model=requested_model,
            use_cache=use_cache,
            prism_fn=prism_fn,
        )
    except RuntimeError as exc:
        if "Out of credits" in str(exc) or "Spend limit reached" in str(exc):
            raise StopRunError(str(exc)) from exc
        raise

    current_tier = route_info["tier"]
    current_model = route_info["model"]
    reason = route_info["reason"]
    prism_result = route_info["prism_result"]

    attempts: list[dict] = []
    flags: list[str] = []
    fallback_fired = False
    use_retry_tokens = False
    length_retried: set[str] = set()
    final_answer = ""
    final_model = current_model

    while len(attempts) < 3:
        max_tok, effort = _model_params(current_tier, current_model, use_retry_tokens)
        res = model_fn(
            api_key=api_key,
            model=current_model,
            prompt_text=text,
            max_tokens=max_tok,
            reasoning_effort=effort,
            use_cache=use_cache,
        )
        attempts.append(res)
        err = res.get("error_kind")

        if err == "out_of_credits":
            raise StopRunError(res.get("content") or "Out of credits")

        if err == "rate_limit":
            fallback_fired = True
            wait_s = min(float(res.get("retry_after") or 2.0), 15.0)
            sleep_fn(wait_s)
            continue

        if err in {"timeout", "server_error"}:
            fallback_fired = True
            up = tier_up(current_tier)
            if up:
                current_tier = up
                current_model = CONFIG["models"][up]["id"]
                use_retry_tokens = False
            else:
                # At frontier -> step down and flag
                down = tier_down(current_tier) or "middle"
                current_tier = down
                current_model = CONFIG["models"][down]["id"]
                use_retry_tokens = False
                if "frontier_step_down" not in flags:
                    flags.append("frontier_step_down")
            continue

        if res["finish_reason"] == "content_filter":
            flags.append("safety_filter_block")
            final_answer = res["content"]
            final_model = current_model
            break

        if res["finish_reason"] == "length" and current_model not in length_retried:
            fallback_fired = True
            length_retried.add(current_model)
            use_retry_tokens = True
            continue

        status, note = check_live_answer(text, task_type, res["content"], res["finish_reason"])
        if status == "ok":
            final_answer = res["content"]
            final_model = current_model
            break

        if status == "safety_block":
            flags.append("safety_filter_block")
            final_answer = res["content"]
            final_model = current_model
            break

        # Refusal or failed live check -> try one tier up; at frontier, flag
        fallback_fired = True
        if status == "refusal" and "refusal" not in flags:
            flags.append("refusal")

        up = tier_up(current_tier)
        if up:
            current_tier = up
            current_model = CONFIG["models"][up]["id"]
            use_retry_tokens = False
        else:
            if status != "refusal":
                flags.append("live_check_failed")
            else:
                flags.append("refusal_at_frontier")
            final_answer = res["content"]
            final_model = current_model
            break
    else:
        if not flags:
            flags.append("max_attempts_exhausted")
        final_answer = attempts[-1].get("content", "")
        final_model = attempts[-1]["model"]

    log_row = build_log_row(
        request_id=request_id,
        configuration=configuration,
        route=final_model,
        reason=reason,
        attempts=attempts,
        prism_result=prism_result,
        quality_score="",
        fallback_fired=fallback_fired,
        flag=";".join(flags),
    )

    return {
        "answer": final_answer,
        "model": final_model,
        "tier": MODEL_TO_TIER.get(final_model, current_tier),
        "reason": reason,
        "attempts": attempts,
        "prism_result": prism_result,
        "fallback_fired": fallback_fired,
        "flag": ";".join(flags),
        "log_row": log_row,
    }


def run_offline_tests() -> None:
    """Verify every failure & fallback branch offline without hitting the API."""
    fake_prism = lambda *_a, **_kw: {
        "input_tokens": 50,
        "output_tokens": 0,
        "cost_inr": 0.0002,
        "latency_ms": 100.0,
        "probabilities": {"risk": 0.02, "easy": 0.90, "medium": 0.07, "hard": 0.03},
    }

    # 0. Label parser handles Oxford commas cleanly
    assert parse_allowed_labels("Classify priority. Reply with one word: Low, Medium, or High.") == {"low", "medium", "high"}
    assert parse_allowed_labels("Reply: Urgent or Normal.") == {"urgent", "normal"}

    # 0b. use_cache=False forwards to Prism as well as chat models
    seen_cache_flags = []
    def spy_prism(*_a, **kw):
        seen_cache_flags.append(kw.get("use_cache"))
        return fake_prism(*_a, **kw)

    handle_request("k", "t0", "Simple question", use_cache=False, prism_fn=spy_prism, model_fn=lambda **kw: {"model": kw["model"], "input_tokens": 5, "output_tokens": 5, "cost_inr": 0.001, "latency_ms": 50.0, "finish_reason": "stop", "content": "OK", "error_kind": None}, sleep_fn=lambda _: None)
    assert seen_cache_flags == [False]

    # 1. finish_reason == "length" retries once on same model with higher max_tokens and logs both
    calls_1 = []

    def mock_length(**kw):
        calls_1.append(kw["max_tokens"])
        if len(calls_1) == 1:
            return {"model": kw["model"], "input_tokens": 20, "output_tokens": 1024, "cost_inr": 0.02, "latency_ms": 500.0, "finish_reason": "length", "content": "", "error_kind": None}
        return {"model": kw["model"], "input_tokens": 20, "output_tokens": 1200, "cost_inr": 0.03, "latency_ms": 600.0, "finish_reason": "stop", "content": "Complete answer.", "error_kind": None}

    r1 = handle_request("k", "t1", "Explain photosynthesis briefly", prism_fn=fake_prism, model_fn=mock_length, sleep_fn=lambda _: None)
    assert calls_1 == [1024, 2048]
    assert r1["log_row"]["models_tried"] == "sarvam-105b->sarvam-105b"
    assert r1["log_row"]["output_tokens"] == 2224
    assert r1["fallback_fired"] is True and r1["flag"] == ""

    # 2. Timeout at frontier steps down to middle (gemma4) and flags
    frontier_prism = lambda *_a, **_kw: {
        "input_tokens": 50, "output_tokens": 0, "cost_inr": 0.0002, "latency_ms": 100.0,
        "probabilities": {"risk": 0.02, "easy": 0.05, "medium": 0.15, "hard": 0.80},
    }

    def mock_frontier_timeout(**kw):
        if kw["model"] == "glm5.3":
            return {"model": "glm5.3", "input_tokens": 0, "output_tokens": 0, "cost_inr": 0.0, "latency_ms": 9000.0, "finish_reason": "timeout", "content": "", "error_kind": "timeout"}
        return {"model": kw["model"], "input_tokens": 30, "output_tokens": 50, "cost_inr": 0.005, "latency_ms": 400.0, "finish_reason": "stop", "content": "Recovered on gemma4.", "error_kind": None}

    r2 = handle_request("k", "t2", "Hard reasoning puzzle", prism_fn=frontier_prism, model_fn=mock_frontier_timeout, sleep_fn=lambda _: None)
    assert r2["model"] == "gemma4" and "frontier_step_down" in r2["flag"]
    assert r2["log_row"]["models_tried"] == "glm5.3->gemma4"

    # 3. Rate limit waits for Retry-After then retries
    slept = []
    rl_count = [0]

    def mock_rate_limit(**kw):
        rl_count[0] += 1
        if rl_count[0] == 1:
            return {"model": kw["model"], "input_tokens": 0, "output_tokens": 0, "cost_inr": 0.0, "latency_ms": 50.0, "finish_reason": "rate_limit", "content": "", "error_kind": "rate_limit", "retry_after": 3.5}
        return {"model": kw["model"], "input_tokens": 10, "output_tokens": 20, "cost_inr": 0.001, "latency_ms": 200.0, "finish_reason": "stop", "content": "OK after wait", "error_kind": None}

    r3 = handle_request("k", "t3", "Simple question", prism_fn=fake_prism, model_fn=mock_rate_limit, sleep_fn=slept.append)
    assert slept == [3.5] and r3["answer"] == "OK after wait"

    # 4. Safety filter block -> does NOT retry, flags for review
    safety_calls = [0]

    def mock_safety(**kw):
        safety_calls[0] += 1
        return {"model": kw["model"], "input_tokens": 10, "output_tokens": 0, "cost_inr": 0.0001, "latency_ms": 100.0, "finish_reason": "content_filter", "content": "", "error_kind": None}

    r4 = handle_request("k", "t4", "Flagged query", prism_fn=fake_prism, model_fn=mock_safety, sleep_fn=lambda _: None)
    assert safety_calls[0] == 1 and r4["flag"] == "safety_filter_block"

    # 5. Broken JSON on cheap -> escalates one tier up to gemma4
    def mock_bad_json(**kw):
        if kw["model"] == "sarvam-105b":
            return {"model": "sarvam-105b", "input_tokens": 20, "output_tokens": 10, "cost_inr": 0.001, "latency_ms": 200.0, "finish_reason": "stop", "content": "{broken json", "error_kind": None}
        return {"model": kw["model"], "input_tokens": 20, "output_tokens": 15, "cost_inr": 0.002, "latency_ms": 300.0, "finish_reason": "stop", "content": '{"name": "A"}', "error_kind": None}

    r5 = handle_request("k", "t5", "Extract name as valid JSON", task_type="extraction", prism_fn=fake_prism, model_fn=mock_bad_json, sleep_fn=lambda _: None)
    assert r5["model"] == "gemma4" and r5["answer"] == '{"name": "A"}' and r5["fallback_fired"] is True

    # 6. Refusal escalates one tier up and flags
    def mock_refusal(**kw):
        if kw["model"] == "sarvam-105b":
            return {"model": "sarvam-105b", "input_tokens": 20, "output_tokens": 10, "cost_inr": 0.001, "latency_ms": 200.0, "finish_reason": "stop", "content": "I'm sorry, I cannot help with that request.", "error_kind": None}
        return {"model": kw["model"], "input_tokens": 20, "output_tokens": 25, "cost_inr": 0.003, "latency_ms": 350.0, "finish_reason": "stop", "content": "Here is the helpful compliance guide.", "error_kind": None}

    r6 = handle_request("k", "t6", "Explain compliance rule", prism_fn=fake_prism, model_fn=mock_refusal, sleep_fn=lambda _: None)
    assert r6["model"] == "gemma4" and "refusal" in r6["flag"]

    # 7. Max 3 attempts cap + out of credits stop
    always_bad = lambda **kw: {"model": kw["model"], "input_tokens": 10, "output_tokens": 5, "cost_inr": 0.001, "latency_ms": 100.0, "finish_reason": "stop", "content": "", "error_kind": None}
    r7 = handle_request("k", "t7", "Simple question", prism_fn=fake_prism, model_fn=always_bad, sleep_fn=lambda _: None)
    assert len(r7["attempts"]) == 3 and r7["log_row"]["models_tried"] == "sarvam-105b->gemma4->glm5.3" and "live_check_failed" in r7["flag"]

    try:
        handle_request("k", "t8", "Simple", prism_fn=fake_prism, model_fn=lambda **kw: {"model": kw["model"], "error_kind": "out_of_credits", "content": "No credits"}, sleep_fn=lambda _: None)
        raise AssertionError("Expected StopRunError")
    except StopRunError:
        pass

    print("Step 7 offline failure-rule tests passed (all 7 scenarios verified)!")


def run_router_on_prompts(
    api_key: str,
    prompts: list[dict],
    dataset_name: str,
    use_cache: bool = True,
) -> tuple[list[dict], list[dict]]:
    rows = []
    details = []
    for idx, p in enumerate(prompts, start=1):
        print(f"[router {idx}/{len(prompts)}] {p['id']} ({p['language']}, expected={p['expected_tier']})...", flush=True)
        res = handle_request(
            api_key=api_key,
            request_id=p["id"],
            text=p["text"],
            task_type=p.get("task_type") or "",
            requested_model="auto",
            configuration="router",
            use_cache=use_cache,
        )
        if "checker_friendly" in p.get("tags", []):
            score, score_type, score_note = check_h39_constraints(res["answer"])
        else:
            score, score_type, score_note = score_response(api_key, p, res["answer"])
        row = dict(res["log_row"])
        row["quality_score"] = score
        rows.append(row)
        details.append(
            {
                "id": p["id"],
                "configuration": "router",
                "expected_tier": p["expected_tier"],
                "routed_tier": res["tier"],
                "model": res["model"],
                "reason": res["reason"],
                "prompt": p["text"],
                "expected_answer": p["expected_answer"],
                "marking_notes": p["marking_notes"],
                "answer": res["answer"],
                "score_type": score_type,
                "quality_score": score,
                "justification": score_note,
                "fallback_fired": res["fallback_fired"],
                "flag": res["flag"],
            }
        )

    RESULTS_DIR.mkdir(exist_ok=True)
    csv_path = RESULTS_DIR / f"{dataset_name}_router.csv"
    details_path = RESULTS_DIR / f"{dataset_name}_router_details.jsonl"
    write_log_rows(csv_path, rows)
    details_path.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in details), encoding="utf-8")

    total_cost = sum(float(r["cost"]) for r in rows)
    latencies = [float(r["latency"]) for r in rows]
    exact_scores = [d["quality_score"] for d in details if d["score_type"] == "exact_match"]
    judge_scores = [d["quality_score"] for d in details if d["score_type"] == "judge"]
    exact_pct = (sum(exact_scores) / len(exact_scores) * 100) if exact_scores else 0.0
    mean_judge = (sum(judge_scores) / len(judge_scores)) if judge_scores else 0.0

    tier_rank = {"cheap": 0, "middle": 1, "frontier": 2}
    exact_tier = sum(1 for d in details if d["routed_tier"] == d["expected_tier"])
    too_cheap = [d["id"] for d in details if tier_rank.get(d["routed_tier"], 1) < tier_rank.get(d["expected_tier"], 1)]
    too_costly = [d["id"] for d in details if tier_rank.get(d["routed_tier"], 1) > tier_rank.get(d["expected_tier"], 1)]

    print(
        f"-> router saved to {csv_path} | cost=Rs {total_cost:.4f} | "
        f"p95_latency={p95(latencies):.1f} ms | exact={exact_pct:.1f}% ({len(exact_scores)}) | "
        f"judge_avg={mean_judge:.2f}/5 ({len(judge_scores)}) | "
        f"tier_match={exact_tier}/{len(details)} | too_cheap={too_cheap} | too_costly={too_costly}"
    )
    return rows, details


def check_h39_constraints(answer: str) -> tuple[float, str, str]:
    """Programmatic checker for H39's 6 writing constraints."""
    text = answer.strip()
    if not text:
        return 1.0, "judge", "Empty response"
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    words = re.findall(r"[A-Za-z]+", text)
    refund_hits = re.findall(r"\brefund\b", text, flags=re.I)
    has_digits = bool(re.search(r"\d", text))
    ends_q = text.endswith("?")
    starts = [re.search(r"[A-Za-z]", s).group(0).lower() for s in sentences if re.search(r"[A-Za-z]", s)]

    failures = []
    if len(sentences) != 4:
        failures.append(f"sentences={len(sentences)} (need 4)")
    if len(refund_hits) != 1:
        failures.append(f"refund_count={len(refund_hits)} (need 1)")
    max_len = max((len(w) for w in words), default=0)
    if max_len > 9:
        long_words = [w for w in words if len(w) > 9]
        failures.append(f"words>9chars={long_words[:3]}")
    if has_digits:
        failures.append("contains_digits")
    if not ends_q:
        failures.append("last_sentence_not_question")
    if len(starts) != 4 or len(set(starts)) != 4:
        failures.append(f"sentence_starts={starts} (need 4 distinct)")

    if not failures:
        return 5.0, "judge", "All 6 H39 constraints passed programmatically."
    return 1.0, "judge", "H39 failed constraints: " + ", ".join(failures)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Step 7 router offline rules and live sets.")
    parser.add_argument("--offline-only", action="store_true", help="Run only offline mock failure tests")
    parser.add_argument("--eval-json", type=str, default=None, help="Optional JSON file with 'tuning'/'held_out' lists")
    parser.add_argument("--split", choices=["tuning", "held_out", "both"], default="tuning")
    args = parser.parse_args()

    run_offline_tests()
    if args.offline_only:
        return

    load_dotenv()
    api_key = os.getenv("SARVAM_API_KEY", "").strip()
    if not api_key:
        print("Missing SARVAM_API_KEY in .env.")
        return

    if args.eval_json:
        data = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
        splits = ["tuning", "held_out"] if args.split == "both" else [args.split]
        for sp in splits:
            if sp in data:
                run_router_on_prompts(api_key, data[sp], dataset_name=f"user_{sp}", use_cache=True)
        print(f"Cumulative API spend: Rs {get_total_spend():.4f} / Rs {MAX_SPEND_INR:.2f}")
        return

    tuning = get_tuning_prompts()
    run_router_on_prompts(api_key, tuning, dataset_name="tuning", use_cache=True)

    # Compare against saved tuning baselines
    for name in ("tuning_always_cheap.csv", "tuning_always_frontier.csv", "tuning_router.csv"):
        rows = read_log_rows(RESULTS_DIR / name)
        if rows:
            c = sum(float(r["cost"]) for r in rows)
            print(f"Saved {name:<28} | rows={len(rows)} | total_cost=Rs {c:.4f}")
    print(f"Cumulative API spend: Rs {get_total_spend():.4f} / Rs {MAX_SPEND_INR:.2f}")


if __name__ == "__main__":
    main()
