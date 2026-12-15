"""Step 5: Centralized router config and deterministic pre-Prism rules."""

import re
from test_sets import get_tuning_prompts

CONFIG = {
    "models": {
        "cheap": {
            "id": "sarvam-105b",
            "max_tokens": 1024,
            "retry_max_tokens": 2048,
            "reasoning_effort": "none",
            "price_in": 10.0,
            "price_out": 25.0,
        },
        "middle": {
            "id": "gemma4",
            "max_tokens": 1500,
            "retry_max_tokens": 3000,
            "reasoning_effort": None,
            "price_in": 35.0,
            "price_out": 90.0,
        },
        "frontier": {
            "id": "glm5.3",
            "max_tokens": 3000,
            "retry_max_tokens": 8192,
            "reasoning_effort": "low",
            "price_in": 126.0,
            "price_out": 390.0,
        },
    },
    "tier_order": ["cheap", "middle", "frontier"],
    "thresholds": {
        "risk": 0.50,
        "hard": 0.36,
        "easy": 0.60,
    },
    "cheap_task_types": ["classification", "extraction"],
    # Whole-word/phrase high-risk terms: English, Hinglish, and Tanglish
    "high_risk_keywords": [
        # Fraud & unauthorised transactions (English)
        "fraud",
        "fraudulent",
        "unauthorised",
        "unauthorized",
        "scam",
        "phishing",
        "sim swap",
        "sim-swap",
        "forged",
        "forgery",
        "embezzle",
        "embezzlement",
        "money laundering",
        "bribe",
        "bribery",
        "extortion",
        "blackmail",
        "cybercrime",
        "cyber crime",
        # Legal & regulatory (English)
        "legal notice",
        "legal action",
        "legal defence",
        "legal defense",
        "lawsuit",
        "litigation",
        "prosecution",
        "statutory",
        "regulatory",
        "court case",
        "high court",
        "supreme court",
        "consumer court",
        "rbi",
        "sebi",
        "cert-in",
        "uidai",
        "dpdp act",
        "aadhaar act",
        "cgst act",
        "companies act",
        "income tax act",
        "section 143",
        "section 132",
        "section 50",
        "section 16",
        "section 201",
        "section 276b",
        "tax evasion",
        "police complaint",
        # Hinglish terms
        "dhokha",
        "dhokhadhadi",
        "farzi",
        "jaali",
        "nakli",
        "thagi",
        "bina permission",
        "bina meri permission",
        "bina anumati",
        "kanooni",
        "gstin",
        # Tanglish terms
        "emaatram",
        "emathu",
        "kalla",
        "thirudittanga",
        "thirudi",
        "thirudappattu",
        "poiyana",
        "sattapadi",
        "legal-a",
        "cybercrime-a",
    ],
}

MODEL_TO_TIER = {v["id"]: tier for tier, v in CONFIG["models"].items()}

# Precompile whole-word/phrase regex patterns (longest phrases first)
_RISK_PATTERNS = [
    (
        kw,
        re.compile(r"(?<!\w)" + re.escape(kw) + r"(?!\w)", flags=re.IGNORECASE),
    )
    for kw in sorted(CONFIG["high_risk_keywords"], key=len, reverse=True)
]


def find_risk_keyword(text: str) -> str | None:
    """Return the first matching high-risk whole word/phrase, or None."""
    for kw, pattern in _RISK_PATTERNS:
        if pattern.search(text):
            return kw
    return None


def apply_rules(
    text: str,
    task_type: str = "",
    requested_model: str = "auto",
) -> dict:
    """Apply deterministic Step 0 (explicit model) and Step 1 (risk keywords) rules."""
    req = (requested_model or "auto").strip()
    if req and req != "auto":
        return {
            "decision": "explicit",
            "model": req,
            "tier": MODEL_TO_TIER.get(req, "unknown"),
            "reason": "explicit_model",
            "matched_keyword": None,
        }

    matched_kw = find_risk_keyword(text)
    if matched_kw is not None:
        return {
            "decision": "frontier",
            "model": CONFIG["models"]["frontier"]["id"],
            "tier": "frontier",
            "reason": f"risk_keyword:{matched_kw}",
            "matched_keyword": matched_kw,
        }

    return {
        "decision": "call_prism",
        "model": None,
        "tier": None,
        "reason": "needs_prism",
        "matched_keyword": None,
        "task_type": (task_type or "").strip().lower(),
    }


def main() -> None:
    # 1. Explicit model bypasses rules even when text has risk keywords
    explicit = apply_rules("Report an unauthorised fraud transaction", requested_model="gemma4")
    assert explicit["decision"] == "explicit" and explicit["model"] == "gemma4"

    # 2. Whole-word/phrase checks (must match true risk, must ignore false friends)
    assert find_risk_keyword("Fake GSTIN and legal notice received") is not None
    assert find_risk_keyword("Yaar ne farzi bill banaya bina permission ke") is not None
    assert find_risk_keyword("Oru kalla account-la panam thirudittanga") is not None
    assert find_risk_keyword("Need to book a badminton court and charge my phone") is None
    assert find_risk_keyword("Fine dining near the lawn for a simple use case") is None

    # 3. Inspect behavior across all 15 tuning prompts (never touching held-out)
    tuning = get_tuning_prompts()
    print("--- Step 5 Rules on 15 Tuning Prompts ---")
    caught = []
    for p in tuning:
        res = apply_rules(p["text"], task_type=p["task_type"])
        if res["decision"] == "frontier":
            caught.append(p["id"])
        print(
            f"{p['id']} | expected={p['expected_tier']:<8} | task={p['task_type'] or '<blank>':<14} "
            f"-> {res['decision']:<10} ({res['reason']})"
        )

    assert "tune_04" not in caught, "False-friend trap tune_04 should NOT match risk keywords"
    assert "tune_11" in caught and "tune_12" in caught, "Keyword risk prompts should match"
    assert "tune_15" not in caught, "Paraphrased risk tune_15 should pass through to Prism"
    print("\nStep 5 rules validation passed! Caught by keywords:", caught)


if __name__ == "__main__":
    main()
