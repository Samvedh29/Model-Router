"""Step 2: CSV request logger with token, cost (INR), and latency aggregation."""

import csv
import json
import tempfile
from pathlib import Path

LOG_COLUMNS = [
    "request_id",
    "configuration",
    "route",
    "reason",
    "prism_probabilities",
    "models_tried",
    "input_tokens",
    "output_tokens",
    "cost",
    "latency",
    "quality_score",
    "fallback_fired",
    "flag",
]


def build_log_row(
    request_id: str,
    configuration: str,
    route: str,
    reason: str,
    attempts: list[dict],
    prism_result: dict | None = None,
    quality_score: float | str = "",
    fallback_fired: bool = False,
    flag: str = "",
) -> dict:
    """Build one CSV row summing Prism (if called) and every model attempt."""
    total_input = 0
    total_output = 0
    total_cost = 0.0
    total_latency = 0.0
    prism_probs_str = ""

    if prism_result:
        total_input += int(prism_result.get("input_tokens", 0))
        total_output += int(prism_result.get("output_tokens", 0))
        total_cost += float(prism_result.get("cost_inr", 0.0))
        total_latency += float(prism_result.get("latency_ms", 0.0))
        probs = prism_result.get("probabilities")
        if probs is not None:
            prism_probs_str = json.dumps(probs, sort_keys=True)

    models_tried = []
    for att in attempts:
        models_tried.append(str(att["model"]))
        total_input += int(att.get("input_tokens", 0))
        total_output += int(att.get("output_tokens", 0))
        total_cost += float(att.get("cost_inr", 0.0))
        total_latency += float(att.get("latency_ms", 0.0))

    return {
        "request_id": request_id,
        "configuration": configuration,
        "route": route,
        "reason": reason,
        "prism_probabilities": prism_probs_str,
        "models_tried": "->".join(models_tried),
        "input_tokens": total_input,
        "output_tokens": total_output,
        "cost": round(total_cost, 8),
        "latency": round(total_latency, 1),
        "quality_score": quality_score,
        "fallback_fired": bool(fallback_fired),
        "flag": flag,
    }


def append_log_row(csv_path: str | Path, row: dict) -> None:
    """Append one row to a CSV file, writing the header if the file is new."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0

    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({col: row.get(col, "") for col in LOG_COLUMNS})


def write_log_rows(csv_path: str | Path, rows: list[dict]) -> None:
    """Overwrite a CSV file with the given list of rows."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in LOG_COLUMNS})


def read_log_rows(csv_path: str | Path) -> list[dict]:
    """Read all rows from a CSV log file."""
    path = Path(csv_path)
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        test_csv = Path(tmpdir) / "test_logs.csv"

        # Case 1: Prism + cheap model (no fallback)
        row1 = build_log_row(
            request_id="sample_01",
            configuration="router",
            route="sarvam-105b",
            reason="prism_difficulty",
            prism_result={
                "input_tokens": 127,
                "output_tokens": 0,
                "cost_inr": 0.000508,
                "latency_ms": 205.1,
                "probabilities": {"risk": 0.04, "easy": 0.89, "medium": 0.08, "hard": 0.03},
            },
            attempts=[
                {
                    "model": "sarvam-105b",
                    "input_tokens": 22,
                    "output_tokens": 452,
                    "cost_inr": 0.011520,
                    "latency_ms": 3320.9,
                }
            ],
            quality_score=5,
            fallback_fired=False,
        )

        # Case 2: Risk keyword -> glm5.3, finish_reason="length" retry (both calls summed)
        row2 = build_log_row(
            request_id="sample_02",
            configuration="router",
            route="glm5.3",
            reason="risk_keyword",
            prism_result=None,
            attempts=[
                {
                    "model": "glm5.3",
                    "input_tokens": 50,
                    "output_tokens": 1024,
                    "cost_inr": 0.405660,
                    "latency_ms": 4100.0,
                },
                {
                    "model": "glm5.3",
                    "input_tokens": 50,
                    "output_tokens": 1400,
                    "cost_inr": 0.552300,
                    "latency_ms": 5200.0,
                },
            ],
            quality_score=4,
            fallback_fired=True,
        )

        append_log_row(test_csv, row1)
        append_log_row(test_csv, row2)

        rows = read_log_rows(test_csv)
        assert len(rows) == 2
        assert list(rows[0].keys()) == LOG_COLUMNS
        assert rows[0]["input_tokens"] == "149"  # 127 (Prism) + 22 (sarvam-105b)
        assert rows[0]["output_tokens"] == "452"
        assert float(rows[0]["cost"]) == round(0.000508 + 0.011520, 8)
        assert rows[0]["latency"] == "3526.0"
        assert rows[1]["models_tried"] == "glm5.3->glm5.3"
        assert rows[1]["input_tokens"] == "100"
        assert rows[1]["output_tokens"] == "2424"
        assert rows[1]["fallback_fired"] == "True"

        print("Step 2 self-test passed! Sample CSV output:\n")
        print(test_csv.read_text(encoding="utf-8").strip())


if __name__ == "__main__":
    main()
