# Sarvam Model Router

A simple Python model router that sends each request to the cheapest Sarvam / Token Factory model capable of answering it reliably, and proves cost, latency, and quality trade-offs with CSV logs and blind evaluation.

## Tech Stack

* **Language & HTTP:** Python 3.12 (`requests`, `python-dotenv`, standard-library `csv` / `json` / `re`)
* **Model Inference:** Sarvam Token Factory OpenAI-compatible Chat API (`POST /v2/chat/completions`) for `sarvam-105b`, `gemma4`, `glm5.3`, and offline judge `deepseekv4.1-flash-1017`
* **Classifier / Router:** Sarvam Prism Decisions API (`POST /v2/systemone`) using `sarvam-prism`
* **Storage & Telemetry:** Per-request CSV logs (`results/`), exact-payload response cache (`.cache/`), and cumulative spend guard (`spend_tracker.json`)

## Architecture & Routing Policy

If the caller explicitly specifies a model, routing is skipped; otherwise, every request passes through a two-stage policy where **language alone never decides the model** and **image/coding cues are never used**. First, a whole-word/phrase keyword filter (covering English, Hinglish, and Tanglish fraud, unauthorised-transaction, legal, and regulatory terms) sends clear high-risk requests straight to the frontier model (`glm5.3`). Everything else goes to `sarvam-prism` (`₹4 / 1M` input tokens, `₹0` output) with `{task_type, text}` to score `P(risk)` and, when needed, difficulty (`easy` / `medium` / `hard`) in a single call: requests with `P(risk) >= 0.50` escalate to `glm5.3`, known `classification` or `extraction` tasks go to the cheap Indic model (`sarvam-105b`), `P(hard) >= 0.36` goes to `glm5.3`, `P(easy) >= 0.60` goes to `sarvam-105b`, and anything remaining (or any Prism failure) falls back to the middle tier (`gemma4`). Finally, every response runs through lightweight live checks (`length` retry, empty/refusal/JSON/label validation, timeout/5xx tier fallback within a 3-attempt cap), and Prism's own tokens, cost, and latency are included in every logged row.

### Flow Diagram

```text
request (model="auto")
   │
   ├─► specific model given? ──► skip routing, call that model
   │
   ├─► Step 5: Rules (whole-word/phrase risk keywords: EN + Hinglish + Tanglish)
   │      └─ match ──► glm5.3 (frontier)
   │
   ├─► Step 6: Sarvam Prism (/v2/systemone, state = {task_type, text})
   │      ├─ P(risk) >= 0.50 ────────────────────► glm5.3 (frontier)
   │      ├─ task_type in {classification, extraction} ► sarvam-105b (cheap)
   │      ├─ P(hard) >= 0.36 ────────────────────► glm5.3 (frontier)
   │      ├─ P(easy) >= 0.60 ────────────────────► sarvam-105b (cheap)
   │      └─ otherwise (or Prism error) ─────────► gemma4 (middle)
   │
   └─► Step 7: Call model (max 3 attempts) ─► live checks & fallbacks ─► Step 2 CSV log
```

* Language alone never decides the tier.
* No image or coding routing cues are used.

---

## Models & Pricing (₹ per 1M tokens, input / output)

| Role | Model ID | Endpoint | ₹ / 1M (In / Out) | Default Settings |
|---|---|---|---:|---|
| Cheap, Indic | `sarvam-105b` | `POST /v2/chat/completions` | 10 / 25 | `max_tokens=1024` (retry `2048`), `reasoning_effort="none"` |
| Middle | `gemma4` | `POST /v2/chat/completions` | 35 / 90 | `max_tokens=1500` (retry `3000`), reasoning off by default |
| Frontier | `glm5.3` | `POST /v2/chat/completions` | 126 / 390 | `max_tokens=3000` (retry `8192`), `reasoning_effort="low"` |
| Classifier | `sarvam-prism` | `POST /v2/systemone` | 4 / 0 | `noul` risk + `choice` difficulty |
| Judge (offline only) | `deepseekv4.1-flash-1017` | `POST /v2/chat/completions` | 14 / 55 | `max_tokens=512` (retry `1024`), `reasoning_effort="none"` |

---

## Setup

1. Install Python dependencies (only `requests` and `python-dotenv` are required):
   ```powershell
   pip install requests python-dotenv
   ```
2. Add your Sarvam API key to `.env` (already listed in `.gitignore`):
   ```text
   SARVAM_API_KEY=your_key_here
   ```
3. **Spend guard & exact-match disk cache:**
   * All API responses are cached on disk in `.cache/` (keyed by endpoint + payload) so identical test calls are not billed twice.
   * Cumulative live spend is tracked in `spend_tracker.json`; execution stops immediately if total spend reaches **₹120**.

---

## Failure Rules (Max 3 Attempts per Request)

* **`finish_reason == "length"`:** Retry once on the same model with higher `max_tokens`; log tokens, cost, and latency of both calls.
* **Timeout or 5xx server error:** Escalate one tier up (`cheap → middle → frontier`); from `frontier`, step down to `gemma4` and flag (`frontier_step_down`).
* **Rate limit (`429`):** Wait for `Retry-After`, then retry.
* **Model refusal:** Escalate one tier up and flag.
* **Safety filter block (`content_filter`):** Do not retry; flag for review (`safety_filter_block`).
* **Live check failed (empty text, invalid classification label, broken JSON):** Escalate one tier up; at `frontier`, flag (`live_check_failed`).
* **Out of credits (`402`) or ₹120 spend cap:** Stop the run immediately.

---

## Project Files & How to Run Each Step

| Step | File | Purpose & Command |
|---|---|---|
| 1 | `call_models.py` | Smoke-test all 5 models once, printing tokens, cost, and latency: `python call_models.py` |
| 2 | `logger.py` | 13-column CSV logger summing Prism + all model attempts: `python logger.py` |
| 3 | `test_sets.py` | 15 synthetic tuning prompts + 40 synthetic held-out prompts (EN/Hinglish/Tanglish): `python test_sets.py` |
| 4 | `baselines.py` | Run `always_cheap` and `always_frontier` baselines + exact-match / blind judge scoring: `python -u baselines.py --dataset tuning` |
| 5 | `rules.py` | Centralized `CONFIG` (keywords, thresholds, model defaults) + deterministic pre-Prism rules: `python rules.py` |
| 6 | `prism.py` | `sarvam-prism` risk + difficulty routing and fallback-to-middle logic: `python -u prism.py` |
| 7 | `router.py` | End-to-end router, live answer checks, failure handling, and offline tests: `python router.py --offline-only` or `python -u router.py` |
| 8 | `report.py` | Fresh 3-way held-out run (`always_cheap`, `always_frontier`, `router`), p95 latency, cost/quality/mistake report, and 10 hand-checked judged answers: `python -u report.py` |

---

## Final Evaluation Summary (3-Way Held-Out Run: `H01`–`H40`)

| Configuration | Total Cost (₹) | p95 Latency (ms) | Exact Match (13) | Blind Judge Avg (27) | Fallbacks |
|---|---:|---:|---:|---:|---:|
| `always_cheap` (`sarvam-105b`) | ₹0.5310 | 11,245.9 | 92.3% | 4.04 / 5 | 4 |
| `always_frontier` (`glm5.3`) | ₹13.1122 | 26,156.0 | 92.3% | 4.37 / 5 | 3 |
| `router` | **₹6.1741** | **21,567.1** | **92.3%** | **4.15 / 5** | **2** |

* **Cost savings vs `always_frontier`:** **52.9%** (₹6.9381 saved across 40 prompts)
* **Tier mismatches vs. quality failures:** `31/40` matched `expected_tier` (`21` cheap, `9` middle, `10` frontier). Of the `6` prompts routed below `expected_tier`, only `2` (`H25`, `H27`) had a quality drop vs. `always_frontier`, while `4` (`H28`, `H29`, `H37`, `H38`) matched `always_frontier`'s `5.0/5` score (and `3` prompts, `H14`, `H15`, `H19`, were routed above `expected_tier`).
* **Evaluation cache caveat:** Chat model calls across all three configurations ran with `use_cache=False`, and offline judge calls cached identical `(prompt, answer)` pairs. In the recorded held-out run, `prism.py` did not accept `use_cache`, so previously seen `sarvam-prism` calls could return from `.cache/` with `0.0 ms` logged for the Prism hop (understating Prism latency on cached hits, though p95 latency is driven by the ~21s+ generation tail). `prism.py` and `router.py` now forward `use_cache=False` to Prism as well.
* Full report & 10 hand-checked judged answers: [results/final_report.md](results/final_report.md)

### What Our Quality Measure Does Not Capture

1. **Exact-match rigidity:** Valid answers that normalize formatting (e.g., ISO date `"2026-11-12"` vs `"12-Nov-2026"`) or add a polite phrase score `0` on exact match even when semantically right.
2. **Single-judge variance and blind spots:** Using one cheap judge (`deepseekv4.1-flash-1017`) can occasionally over-penalize harmless extras (e.g., `H14` adding a 4th bonus tip) or miss subtle arithmetic/citation hallucinations unless verified against explicit marking notes.
3. **Single-turn scope only:** The 40 held-out prompts are single-turn; the metric does not capture multi-turn context retention, memory drift, or session-affinity latency gains (`gemma4`).
4. **Production UX & business outcomes:** It does not measure streaming time-to-first-token (TTFT), tail latency under concurrent load, brand tone consistency, or downstream business impact (support deflection rate, CSAT, or compliance risk cost).

---

## Trade-Offs Considered and Dropped

1. **`sarvam-prism` vs. generative LLM router or training our own classifier:** Prompting a chat LLM to output a JSON tier adds generation latency and parsing fragility, while training a custom classifier requires thousands of labeled production logs we don't have yet. `sarvam-prism` returns calibrated probabilities in ~200 ms at ₹4/1M input tokens (`₹0` output), though it keeps a network hop on non-keyword traffic.
2. **Small whole-word keyword list + Prism risk gate vs. expanding keywords:** Broad substring keywords caused false escalations on harmless queries (`T09` *"consumer court"*, `H19` *"'fraud' ka matlab"*). We kept whole-word/phrase matching only for unmistakable terms and relied on Prism's `noul` risk check (`P(risk) >= 0.50`) to catch keyword-evasion fraud (`H33`, `H34` both scored `0.97`).
3. **Raising `P(hard)` from `0.20` to `0.36`:** At `0.20`, medium prompts with `P(medium) = 0.60–0.70` spilled onto expensive `glm5.3`. Tuning to `0.36` on the tuning sets cut cost without hurting accuracy, at the acceptable trade-off of `H37`/`H38` landing on `gemma4` (where both still scored `5/5`).
4. **Disabling reasoning on `sarvam-105b` (`"none"`) and minimizing on `glm5.3` (`"low"`):** Default thinking caused `sarvam-105b` to spend hundreds of tokens on 1-word classification, beating the point of a cheap tier. Turning thinking off made `sarvam-105b` fast and ~12× cheaper, at the cost of occasional mental-math slips (`H18`). On `glm5.3`, thinking cannot be disabled, so we set `"low"` and bumped `max_tokens` (`3000` / `8192` retry) to stop thinking-budget empty responses.
5. **Deferred features (out of scope for v1):** **Circuit breakers**, **semantic caching** (`embeddinggemma-2`), and an automated **sampling-and-judging feedback loop** were dropped from v1 to avoid operational complexity before proving baseline routing economics; all logged fields needed to add them later are already captured.

---

## Scaling Inside a Customer VPC or Air-Gapped Deployment

1. **Swap endpoints without changing router logic:** Because the router talks to an OpenAI-compatible `POST /v2/chat/completions` contract, pointing `CHAT_URL` to an internal gateway (e.g., vLLM, SGLang, or Sarvam self-hosted/SageMaker containers inside the customer VPC) lets `sarvam-105b`, `gemma4`, and `glm5.3` (or local open-weight equivalents) run completely air-gapped with zero external egress.
2. **Air-gapped classification:** If `sarvam-prism` is deployed inside the VPC, keep `PRISM_URL` internal; in a fully disconnected rack without Prism, replace `prism.py` behind the same `route_request(...)` interface with a distilled local classifier (e.g., fine-tuned DeBERTa/ModernBERT or logistic regression over local `embeddinggemma-2` vectors trained on logged traffic).
3. **Production serving & observability:** Replace the synchronous CLI script and local CSV/JSON files with stateless FastAPI/worker replicas behind an internal load balancer, Redis for shared exact/semantic response caching and `429`/spend counters, and Postgres/ClickHouse for asynchronous per-request telemetry.
4. **Reliability & governance at scale:** Add per-tier **circuit breakers** (short-circuiting a degraded tier rather than waiting for timeouts on every request), per-tenant ₹/token budgets, and an offline **sampling-and-judging loop** running inside the VPC on a random 5–10% traffic slice + flagged/fallback rows to detect quality drift early.
