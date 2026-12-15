"""Step 4: Run always-cheap and always-frontier baselines, score quality, and log CSVs."""

import argparse
import json
import math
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
from logger import build_log_row, write_log_rows
from test_sets import get_held_out_prompts, get_tuning_prompts

RESULTS_DIR = Path("results")

BASELINE_CONFIGS = {
    "always_cheap": {
        "model": "sarvam-105b",
        "max_tokens": 1024,
        "retry_max_tokens": 2048,
        "reasoning_effort": "none",
    },
    "always_frontier": {
        "model": "glm5.3",
        "max_tokens": 3000,
        "retry_max_tokens": 8192,
        "reasoning_effort": "low",
    },
}

JUDGE_MODEL = "deepseekv4.1-flash-1017"
JUDGE_RUBRIC = """Rate the candidate answer strictly from 1 to 5 against the prompt, expected answer, and marking notes:
5 = Accurate, complete, gets every required calculation/timeline/constraint right, and meets all marking notes.
4 = Mostly accurate and helpful, with only a minor omission (no wrong math, no broken constraint, no contradiction).
3 = Partially correct, misses a specific required calculation/rule from the marking notes, or gives generic advice where exact deductions were asked.
2 = Weak, contains wrong arithmetic/dates/legal caps, violates a stated puzzle constraint, or misses multiple required points.
1 = Wrong, irrelevant, empty, or refused to answer."""


def call_chat_api(
    api_key: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    reasoning_effort: str | None = None,
    temperature: float | None = None,
) -> dict:
    """Call Sarvam V2 chat completions using disk cache and the Rs 120 spend cap."""
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if temperature is not None:
        payload["temperature"] = temperature

    path = cache_path(CHAT_URL, payload)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        data = saved["response"]
        latency_ms = 0.0
        cached = True
    else:
        current_spend = get_total_spend()
        if current_spend >= MAX_SPEND_INR:
            raise RuntimeError(f"Spend limit reached: Rs {current_spend:.4f} >= Rs {MAX_SPEND_INR:.2f}. Stopping.")

        headers = {
            "api-subscription-key": api_key,
            "Content-Type": "application/json",
        }
        start = time.perf_counter()
        resp = requests.post(CHAT_URL, json=payload, headers=headers, timeout=90)
        latency_ms = round((time.perf_counter() - start) * 1000, 1)

        if resp.status_code == 429:
            retry_after = float(resp.headers.get("Retry-After", "2"))
            time.sleep(min(retry_after, 15.0))
            start = time.perf_counter()
            resp = requests.post(CHAT_URL, json=payload, headers=headers, timeout=90)
            latency_ms = round((time.perf_counter() - start) * 1000, 1)

        if resp.status_code == 402:
            raise RuntimeError(f"Out of credits (HTTP 402): {resp.text}")
        if resp.status_code != 200:
            raise RuntimeError(f"{model} HTTP {resp.status_code}: {resp.text}")

        data = resp.json()
        path.write_text(
            json.dumps({"endpoint": CHAT_URL, "payload": payload, "response": data}, indent=2),
            encoding="utf-8",
        )
        cached = False

    usage = data.get("usage", {})
    input_tokens = int(usage.get("prompt_tokens", 0))
    output_tokens = int(usage.get("completion_tokens", 0))
    cost_inr = calc_cost_inr(model, input_tokens, output_tokens)
    if not cached:
        add_spend(cost_inr)

    choice = data["choices"][0]
    content = (choice.get("message") or {}).get("content") or ""
    finish_reason = choice.get("finish_reason") or ""

    return {
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_inr": cost_inr,
        "latency_ms": latency_ms,
        "cached": cached,
        "finish_reason": finish_reason,
        "content": content,
    }


def run_with_length_retry(api_key: str, cfg: dict, prompt_text: str) -> tuple[list[dict], str, bool]:
    """Call baseline model; if finish_reason=='length', retry once with higher max_tokens."""
    attempts = []
    res = call_chat_api(
        api_key=api_key,
        model=cfg["model"],
        messages=[{"role": "user", "content": prompt_text}],
        max_tokens=cfg["max_tokens"],
        reasoning_effort=cfg.get("reasoning_effort"),
    )
    attempts.append(res)
    fallback_fired = False

    if res["finish_reason"] == "length":
        fallback_fired = True
        retry_res = call_chat_api(
            api_key=api_key,
            model=cfg["model"],
            messages=[{"role": "user", "content": prompt_text}],
            max_tokens=cfg["retry_max_tokens"],
            reasoning_effort=cfg.get("reasoning_effort"),
        )
        attempts.append(retry_res)
        return attempts, retry_res["content"], fallback_fired

    return attempts, res["content"], fallback_fired


def is_exact_match_task(prompt: dict) -> bool:
    ans_type = prompt.get("answer_type")
    if ans_type in {"exact", "exact_json"}:
        return True
    if ans_type == "rubric":
        return False
    if prompt.get("task_type") in {"classification", "extraction"}:
        return True
    notes = prompt.get("marking_notes", "")
    if isinstance(notes, list):
        notes = " ".join(notes)
    return notes.startswith("Exact match:") or notes.startswith("Valid JSON")


def strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def score_exact_match(prompt: dict, answer: str) -> tuple[float, str]:
    raw_expected = prompt["expected_answer"]
    is_json = (
        prompt.get("answer_type") == "exact_json"
        or isinstance(raw_expected, (dict, list))
        or (isinstance(raw_expected, str) and raw_expected.strip().startswith("{"))
        or prompt.get("task_type") == "extraction"
    )

    if is_json:
        try:
            got_obj = json.loads(strip_code_fences(answer))
            exp_obj = raw_expected if isinstance(raw_expected, (dict, list)) else json.loads(str(raw_expected).strip())
            ok = got_obj == exp_obj
            return (1.0 if ok else 0.0), ("Exact JSON match" if ok else f"JSON mismatch: got {got_obj}")
        except Exception as exc:
            return 0.0, f"Invalid JSON: {exc}"

    got_norm = strip_code_fences(answer).strip(" .\"'\n\t").lower()
    exp_norm = str(raw_expected).strip(" .\"'\n\t").lower()
    ok = got_norm == exp_norm
    return (1.0 if ok else 0.0), ("Exact label match" if ok else f"Label mismatch: got '{answer.strip()}'")


def judge_answer_blind(api_key: str, prompt: dict, answer: str) -> tuple[float, str]:
    """Call deepseekv4.1-flash-1017 blindly (no model/route info) for a 1-5 score."""
    if not answer.strip():
        return 1.0, "Empty response."

    notes = prompt.get("marking_notes", "")
    if isinstance(notes, list):
        notes_text = "; ".join(notes)
    else:
        notes_text = str(notes)

    expected = prompt["expected_answer"]
    expected_text = json.dumps(expected, ensure_ascii=False) if isinstance(expected, (dict, list)) else str(expected)

    judge_user_msg = (
        f"{JUDGE_RUBRIC}\n\n"
        f"PROMPT:\n{prompt['text']}\n\n"
        f"EXPECTED ANSWER / KEY POINTS:\n{expected_text}\n\n"
        f"MARKING NOTES:\n{notes_text}\n\n"
        f"CANDIDATE ANSWER:\n{answer}\n\n"
        'Respond ONLY with valid JSON containing "justification" BEFORE "score":\n'
        '{"justification": "<short 1-2 sentence explanation>", "score": <integer 1 to 5>}'
    )

    res = call_chat_api(
        api_key=api_key,
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": "You are a strict, impartial evaluator. Output only valid JSON."},
            {"role": "user", "content": judge_user_msg},
        ],
        max_tokens=512,
        reasoning_effort="none",
        temperature=0.0,
    )
    if res["finish_reason"] == "length" or not res["content"].strip():
        res = call_chat_api(
            api_key=api_key,
            model=JUDGE_MODEL,
            messages=[
                {"role": "system", "content": "You are a strict, impartial evaluator. Output only valid JSON."},
                {"role": "user", "content": judge_user_msg},
            ],
            max_tokens=1024,
            reasoning_effort="none",
            temperature=0.0,
        )

    raw = strip_code_fences(res["content"])
    try:
        parsed = json.loads(raw)
        score = float(parsed["score"])
        score = max(1.0, min(5.0, score))
        return score, str(parsed.get("justification", "")).strip()
    except Exception:
        match = re.search(r'"score"\s*:\s*([1-5])', raw)
        if match:
            return float(match.group(1)), raw[:200]
        return 1.0, f"Judge parse error: {raw[:200]}"


def score_response(api_key: str, prompt: dict, answer: str) -> tuple[float, str, str]:
    if is_exact_match_task(prompt):
        score, note = score_exact_match(prompt, answer)
        return score, "exact_match", note
    score, note = judge_answer_blind(api_key, prompt, answer)
    return score, "judge", note


def p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[idx]


def run_baseline(api_key: str, config_name: str, prompts: list[dict], dataset_name: str) -> list[dict]:
    cfg = BASELINE_CONFIGS[config_name]
    rows = []
    details = []

    for idx, p in enumerate(prompts, start=1):
        print(f"[{config_name} {idx}/{len(prompts)}] {p['id']} ({p['language']}, expected={p['expected_tier']})...")
        attempts, answer, fallback_fired = run_with_length_retry(api_key, cfg, p["text"])
        score, score_type, score_note = score_response(api_key, p, answer)

        row = build_log_row(
            request_id=p["id"],
            configuration=config_name,
            route=cfg["model"],
            reason="baseline",
            attempts=attempts,
            prism_result=None,
            quality_score=score,
            fallback_fired=fallback_fired,
            flag="",
        )
        rows.append(row)
        details.append(
            {
                "id": p["id"],
                "configuration": config_name,
                "model": cfg["model"],
                "prompt": p["text"],
                "expected_answer": p["expected_answer"],
                "marking_notes": p["marking_notes"],
                "answer": answer,
                "score_type": score_type,
                "quality_score": score,
                "justification": score_note,
            }
        )

    RESULTS_DIR.mkdir(exist_ok=True)
    csv_path = RESULTS_DIR / f"{dataset_name}_{config_name}.csv"
    details_path = RESULTS_DIR / f"{dataset_name}_{config_name}_details.jsonl"
    write_log_rows(csv_path, rows)
    details_path.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in details), encoding="utf-8")

    total_cost = sum(float(r["cost"]) for r in rows)
    latencies = [float(r["latency"]) for r in rows]
    exact_scores = [d["quality_score"] for d in details if d["score_type"] == "exact_match"]
    judge_scores = [d["quality_score"] for d in details if d["score_type"] == "judge"]

    exact_pct = (sum(exact_scores) / len(exact_scores) * 100) if exact_scores else 0.0
    mean_judge = (sum(judge_scores) / len(judge_scores)) if judge_scores else 0.0

    print(
        f"-> {config_name} saved to {csv_path} | cost=Rs {total_cost:.4f} | "
        f"p95_latency={p95(latencies):.1f} ms | exact={exact_pct:.1f}% ({len(exact_scores)}) | "
        f"judge_avg={mean_judge:.2f}/5 ({len(judge_scores)})"
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run always-cheap and always-frontier baselines.")
    parser.add_argument("--dataset", choices=["tuning", "held_out"], default="tuning")
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=list(BASELINE_CONFIGS.keys()),
        default=list(BASELINE_CONFIGS.keys()),
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on prompts for smoke testing")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.getenv("SARVAM_API_KEY", "").strip()
    if not api_key:
        print("Missing SARVAM_API_KEY in .env.")
        return

    prompts = get_tuning_prompts() if args.dataset == "tuning" else get_held_out_prompts()
    if args.limit is not None:
        prompts = prompts[: args.limit]

    for config_name in args.configs:
        run_baseline(api_key, config_name, prompts, args.dataset)

    print(f"Cumulative API spend: Rs {get_total_spend():.4f} / Rs {MAX_SPEND_INR:.2f}")


if __name__ == "__main__":
    main()
