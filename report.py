"""Step 8: Fresh 3-way held-out evaluation (always_cheap, always_frontier, router) and final report."""

import argparse
import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv

from call_models import MAX_SPEND_INR, get_total_spend
from logger import build_log_row, read_log_rows, write_log_rows
from test_sets import get_held_out_prompts
from baselines import p95, score_response
from rules import CONFIG
from router import (
    StopRunError,
    check_h39_constraints,
    handle_request,
    invoke_model_once,
)

RESULTS_DIR = Path("results")
TIER_RANK = {"cheap": 0, "middle": 1, "frontier": 2}


def run_fresh_baseline(
    api_key: str,
    config_name: str,
    tier: str,
    prompts: list[dict],
) -> tuple[list[dict], list[dict]]:
    """Run a pure single-model baseline (fresh, use_cache=False) with 429 & length retry."""
    cfg = CONFIG["models"][tier]
    model = cfg["id"]
    rows = []
    details = []

    for idx, p in enumerate(prompts, start=1):
        print(f"[{config_name} {idx}/{len(prompts)}] {p['id']} ({p['language']})...", flush=True)
        attempts = []
        fallback_fired = False
        flags = []
        use_retry_tokens = False
        length_retried = False
        answer = ""

        while len(attempts) < 3:
            max_tok = cfg["retry_max_tokens"] if use_retry_tokens else cfg["max_tokens"]
            res = invoke_model_once(
                api_key=api_key,
                model=model,
                prompt_text=p["text"],
                max_tokens=max_tok,
                reasoning_effort=cfg.get("reasoning_effort"),
                use_cache=False,
            )
            attempts.append(res)
            err = res.get("error_kind")

            if err == "out_of_credits":
                raise StopRunError(res.get("content") or "Out of credits")
            if err == "rate_limit":
                fallback_fired = True
                time.sleep(min(float(res.get("retry_after") or 2.0), 15.0))
                continue
            if err in {"timeout", "server_error"}:
                fallback_fired = True
                flags.append(err)
                continue
            if res["finish_reason"] == "content_filter":
                flags.append("safety_filter_block")
                answer = res["content"]
                break
            if res["finish_reason"] == "length" and not length_retried:
                fallback_fired = True
                length_retried = True
                use_retry_tokens = True
                continue

            answer = res["content"]
            break
        else:
            flags.append("max_attempts_exhausted")
            answer = attempts[-1].get("content", "")

        if "checker_friendly" in p.get("tags", []):
            score, score_type, note = check_h39_constraints(answer)
        else:
            score, score_type, note = score_response(api_key, p, answer)

        row = build_log_row(
            request_id=p["id"],
            configuration=config_name,
            route=model,
            reason="baseline",
            attempts=attempts,
            prism_result=None,
            quality_score=score,
            fallback_fired=fallback_fired,
            flag=";".join(flags),
        )
        rows.append(row)
        details.append(
            {
                "id": p["id"],
                "configuration": config_name,
                "expected_tier": p["expected_tier"],
                "routed_tier": tier,
                "model": model,
                "reason": "baseline",
                "language": p["language"],
                "prompt": p["text"],
                "expected_answer": p["expected_answer"],
                "marking_notes": p["marking_notes"],
                "answer": answer,
                "score_type": score_type,
                "quality_score": score,
                "justification": note,
                "fallback_fired": fallback_fired,
                "flag": ";".join(flags),
            }
        )

    return rows, details


def run_fresh_router(api_key: str, prompts: list[dict]) -> tuple[list[dict], list[dict]]:
    """Run the full router fresh (use_cache=False) on every prompt."""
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
            use_cache=False,
        )
        if "checker_friendly" in p.get("tags", []):
            score, score_type, note = check_h39_constraints(res["answer"])
        else:
            score, score_type, note = score_response(api_key, p, res["answer"])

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
                "language": p["language"],
                "prompt": p["text"],
                "expected_answer": p["expected_answer"],
                "marking_notes": p["marking_notes"],
                "answer": res["answer"],
                "score_type": score_type,
                "quality_score": score,
                "justification": note,
                "fallback_fired": res["fallback_fired"],
                "flag": res["flag"],
            }
        )
    return rows, details


def summarize_config(name: str, rows: list[dict], details: list[dict]) -> dict:
    total_cost = sum(float(r["cost"]) for r in rows)
    latencies = [float(r["latency"]) for r in rows]
    exact_scores = [d["quality_score"] for d in details if d["score_type"] == "exact_match"]
    judge_scores = [d["quality_score"] for d in details if d["score_type"] == "judge"]
    fallbacks = sum(1 for r in rows if str(r["fallback_fired"]) == "True")
    flagged = [r["request_id"] for r in rows if r["flag"]]
    return {
        "name": name,
        "count": len(rows),
        "total_cost": total_cost,
        "p95_latency": p95(latencies),
        "exact_pct": (sum(exact_scores) / len(exact_scores) * 100) if exact_scores else 0.0,
        "exact_n": len(exact_scores),
        "judge_avg": (sum(judge_scores) / len(judge_scores)) if judge_scores else 0.0,
        "judge_n": len(judge_scores),
        "fallbacks": fallbacks,
        "flagged": flagged,
    }


def analyze_mistakes(router_details: list[dict], frontier_details: list[dict]) -> tuple[list[dict], list[dict]]:
    frontier_by_id = {d["id"]: d for d in frontier_details}
    too_cheap = []
    too_costly = []
    for d in router_details:
        r_rank = TIER_RANK.get(d["routed_tier"], 1)
        e_rank = TIER_RANK.get(d["expected_tier"], 1)
        f_score = frontier_by_id[d["id"]]["quality_score"]
        entry = {
            "id": d["id"],
            "language": d["language"],
            "expected_tier": d["expected_tier"],
            "routed_tier": d["routed_tier"],
            "model": d["model"],
            "reason": d["reason"],
            "router_score": d["quality_score"],
            "frontier_score": f_score,
        }
        if r_rank < e_rank:
            too_cheap.append(entry)
        elif r_rank > e_rank:
            too_costly.append(entry)
    return too_cheap, too_costly


def pick_10_judged_samples(router_details: list[dict]) -> list[dict]:
    """Pick 10 diverse judged answers across tiers, scores, and languages for manual review."""
    judged = [d for d in router_details if d["score_type"] == "judge"]
    # Sort to surface interesting mix: low scores first, plus spread across cheap/middle/frontier
    chosen = []
    seen = set()
    for bucket_fn in [
        lambda d: d["quality_score"] <= 3.0,
        lambda d: d["routed_tier"] == "cheap" and d["quality_score"] >= 4.0,
        lambda d: d["routed_tier"] == "middle" and d["quality_score"] >= 4.0,
        lambda d: d["routed_tier"] == "frontier" and d["quality_score"] >= 4.0,
    ]:
        for d in judged:
            if len(chosen) >= 10:
                break
            if d["id"] not in seen and bucket_fn(d):
                chosen.append(d)
                seen.add(d["id"])
    for d in judged:
        if len(chosen) >= 10:
            break
        if d["id"] not in seen:
            chosen.append(d)
            seen.add(d["id"])
    return chosen


def write_report(
    summaries: list[dict],
    router_details: list[dict],
    too_cheap: list[dict],
    too_costly: list[dict],
    samples_10: list[dict],
    dataset_label: str,
) -> Path:
    frontier_cost = next(s["total_cost"] for s in summaries if s["name"] == "always_frontier")
    router_cost = next(s["total_cost"] for s in summaries if s["name"] == "router")
    savings_pct = ((frontier_cost - router_cost) / frontier_cost * 100) if frontier_cost else 0.0

    tier_counts = {}
    for d in router_details:
        tier_counts[d["routed_tier"]] = tier_counts.get(d["routed_tier"], 0) + 1
    exact_tier_hits = sum(1 for d in router_details if d["routed_tier"] == d["expected_tier"])

    lines = [
        f"# Final Evaluation Report ({dataset_label}, 3-way run)",
        "",
        "## 1. Overall Comparison",
        "",
        "| Configuration | Total Cost (INR) | p95 Latency (ms) | Exact Match | Blind Judge Avg (1-5) | Fallbacks | Flagged |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for s in summaries:
        lines.append(
            f"| `{s['name']}` | Rs {s['total_cost']:.4f} | {s['p95_latency']:.1f} | "
            f"{s['exact_pct']:.1f}% ({s['exact_n']}) | {s['judge_avg']:.2f}/5 ({s['judge_n']}) | "
            f"{s['fallbacks']} | {', '.join(s['flagged']) or 'none'} |"
        )

    under_quality_drop = [m for m in too_cheap if m["router_score"] < m["frontier_score"]]
    under_quality_matched = [m for m in too_cheap if m["router_score"] >= m["frontier_score"]]

    lines.extend(
        [
            "",
            f"- **Router cost savings vs `always_frontier`:** **{savings_pct:.1f}%** (Rs {frontier_cost - router_cost:.4f} saved across {len(router_details)} prompts)",
            f"- **Router tier distribution:** {tier_counts} | **Exact tier match:** {exact_tier_hits}/{len(router_details)}",
            "- **Evaluation cache note:** Chat model calls in all three configurations ran with `use_cache=False`. In the initial recorded run, `prism.py` did not accept `use_cache`, so previously seen `sarvam-prism` calls could hit `.cache/` with `0.0 ms` logged for the Prism hop (understating Prism latency by ~200 ms on cached hits, though p95 is still governed by the ~21s+ generation tail). `prism.py` and `router.py` now forward `use_cache=False` to Prism as well.",
            "",
            "## 2. Tier Mismatches vs. Quality Failures",
            "",
            f"### Under-routed with quality drop ({len(under_quality_drop)})",
        ]
    )
    if under_quality_drop:
        for m in under_quality_drop:
            lines.append(
                f"- **{m['id']}** ({m['language']}): expected `{m['expected_tier']}`, routed `{m['routed_tier']}` "
                f"(`{m['model']}`, `{m['reason']}`), router score `{m['router_score']}` vs frontier `{m['frontier_score']}`"
            )
    else:
        lines.append("- None.")

    lines.extend(["", f"### Under-routed, matched or beat frontier quality ({len(under_quality_matched)})"])
    if under_quality_matched:
        for m in under_quality_matched:
            lines.append(
                f"- **{m['id']}** ({m['language']}): expected `{m['expected_tier']}`, routed `{m['routed_tier']}` "
                f"(`{m['model']}`, `{m['reason']}`), router score `{m['router_score']}` vs frontier `{m['frontier_score']}`"
            )
    else:
        lines.append("- None.")

    lines.extend(["", f"### Over-routed / Too Costly ({len(too_costly)})"])
    if too_costly:
        for m in too_costly:
            lines.append(
                f"- **{m['id']}** ({m['language']}): expected `{m['expected_tier']}`, routed `{m['routed_tier']}` "
                f"(`{m['model']}`, `{m['reason']}`), router score `{m['router_score']}` vs frontier `{m['frontier_score']}`"
            )
    else:
        lines.append("- None.")

    lines.extend(["", "## 3. 10 Judged Answers to Check by Hand", ""])
    for i, d in enumerate(samples_10, start=1):
        lines.extend(
            [
                f"### {i}. {d['id']} ({d['language']} | routed `{d['model']}` via `{d['reason']}` | score `{d['quality_score']}/5`)",
                f"**Prompt:** {d['prompt']}",
                f"**Answer:** {d['answer']}",
                f"**Blind Judge Justification:** {d['justification']}",
                "",
            ]
        )

    report_path = RESULTS_DIR / "final_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 8: Fresh 3-way held-out evaluation and final report.")
    parser.add_argument(
        "--dataset",
        choices=["user_held_out", "builtin_held_out"],
        default="user_held_out",
        help="Which 40-prompt held-out set to run fresh (default: user_held_out)",
    )
    parser.add_argument(
        "--from-saved",
        action="store_true",
        help="Regenerate final_report.md from already-saved results/final_held_out_* files without API calls",
    )
    args = parser.parse_args()

    if args.dataset == "user_held_out":
        prompts = json.loads(Path("user_eval_sets.json").read_text(encoding="utf-8"))["held_out"]
        label = "User Held-Out H01-H40"
    else:
        prompts = get_held_out_prompts()
        label = "Built-in Held-Out hold_01-hold_40"

    RESULTS_DIR.mkdir(exist_ok=True)

    if args.from_saved:
        cheap_rows = read_log_rows(RESULTS_DIR / "final_held_out_always_cheap.csv")
        frontier_rows = read_log_rows(RESULTS_DIR / "final_held_out_always_frontier.csv")
        router_rows = read_log_rows(RESULTS_DIR / "final_held_out_router.csv")
        cheap_details = [json.loads(line) for line in (RESULTS_DIR / "final_held_out_always_cheap_details.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        frontier_details = [json.loads(line) for line in (RESULTS_DIR / "final_held_out_always_frontier_details.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        router_details = [json.loads(line) for line in (RESULTS_DIR / "final_held_out_router_details.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        load_dotenv()
        api_key = os.getenv("SARVAM_API_KEY", "").strip()
        if not api_key:
            print("Missing SARVAM_API_KEY in .env.")
            return

        cheap_rows, cheap_details = run_fresh_baseline(api_key, "always_cheap", "cheap", prompts)
        write_log_rows(RESULTS_DIR / "final_held_out_always_cheap.csv", cheap_rows)
        (RESULTS_DIR / "final_held_out_always_cheap_details.jsonl").write_text(
            "\n".join(json.dumps(d, ensure_ascii=False) for d in cheap_details), encoding="utf-8"
        )

        frontier_rows, frontier_details = run_fresh_baseline(api_key, "always_frontier", "frontier", prompts)
        write_log_rows(RESULTS_DIR / "final_held_out_always_frontier.csv", frontier_rows)
        (RESULTS_DIR / "final_held_out_always_frontier_details.jsonl").write_text(
            "\n".join(json.dumps(d, ensure_ascii=False) for d in frontier_details), encoding="utf-8"
        )

        router_rows, router_details = run_fresh_router(api_key, prompts)
        write_log_rows(RESULTS_DIR / "final_held_out_router.csv", router_rows)
        (RESULTS_DIR / "final_held_out_router_details.jsonl").write_text(
            "\n".join(json.dumps(d, ensure_ascii=False) for d in router_details), encoding="utf-8"
        )

    summaries = [
        summarize_config("always_cheap", cheap_rows, cheap_details),
        summarize_config("always_frontier", frontier_rows, frontier_details),
        summarize_config("router", router_rows, router_details),
    ]
    too_cheap, too_costly = analyze_mistakes(router_details, frontier_details)
    samples_10 = pick_10_judged_samples(router_details)
    report_path = write_report(summaries, router_details, too_cheap, too_costly, samples_10, label)

    print("\n=== STEP 8 FINAL SUMMARY ===")
    for s in summaries:
        print(
            f"{s['name']:<16} | cost=Rs {s['total_cost']:.4f} | p95={s['p95_latency']:.1f} ms | "
            f"exact={s['exact_pct']:.1f}% ({s['exact_n']}) | judge={s['judge_avg']:.2f}/5 ({s['judge_n']}) | "
            f"fallbacks={s['fallbacks']} | flagged={s['flagged']}"
        )
    print(f"Too cheap ({len(too_cheap)}): {[m['id'] for m in too_cheap]}")
    print(f"Too costly ({len(too_costly)}): {[m['id'] for m in too_costly]}")
    print(f"Report written to {report_path}")
    print(f"Cumulative API spend: Rs {get_total_spend():.4f} / Rs {MAX_SPEND_INR:.2f}")


if __name__ == "__main__":
    main()
