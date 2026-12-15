"""Evaluate 20 SQL-grounded business questions against the Gemini RAG answer.

The questions and gold answers are generated after cleaning. This prevents made-up
numbers in both the test set and the reported score.
"""
from __future__ import annotations

import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import DB_PATH, answer_question
from src.report import main as write_readme_report

load_dotenv(ROOT / ".env")


def sql_value(sql: str, params: tuple = ()):
    with sqlite3.connect(DB_PATH) as conn:
        return conn.execute(sql, params).fetchone()[0]


def make_questions() -> list[dict]:
    """Use ten top localities x two metrics = exactly 20 business questions."""
    with sqlite3.connect(DB_PATH) as conn:
        localities = pd.read_sql_query(
            "SELECT locality FROM listings GROUP BY locality ORDER BY COUNT(*) DESC LIMIT 10", conn
        )["locality"].tolist()
    if len(localities) < 10:
        raise ValueError("The cleaned data has fewer than 10 localities; cannot form 20 questions.")
    questions = []
    for locality in localities:
        count = sql_value("SELECT COUNT(*) FROM listings WHERE locality = ?", (locality,))
        avg = sql_value("SELECT ROUND(AVG(price_inr), 0) FROM listings WHERE locality = ?", (locality,))
        questions.extend([
            {"question": f"How many listings are in {locality}?", "expected": str(int(count)), "metric": "listing count"},
            {"question": f"What is the average listed price in {locality} in INR?", "expected": str(int(avg)), "metric": "average price"},
        ])
    return questions


def number_matches(answer: str, expected: str) -> bool:
    """Accept commas/currency punctuation but require the SQL number to appear."""
    compact = re.sub(r"[^0-9]", "", answer)
    return expected in compact


def main() -> None:
    questions = make_questions()
    results = []
    for item in questions:
        try:
            answer, facts = answer_question(item["question"])
            correct = number_matches(answer, item["expected"])
            why = "" if correct else "Gemini did not state the SQL-grounded number exactly; inspect retrieved facts and wording."
        except Exception as error:
            answer, facts, correct, why = "", [], False, f"System error: {error}"
        results.append({**item, "rag_answer": answer, "retrieved_facts": " | ".join(facts), "correct": correct, "failure_reason": why})
    frame = pd.DataFrame(results)
    frame.to_csv(ROOT / "evaluation" / "rag_evaluation_results.csv", index=False)
    correct = int(frame["correct"].sum())
    print(f"Correct: {correct}/{len(frame)}")
    print(f"Accuracy: {100 * correct / len(frame):.2f}%")
    failed = frame[~frame["correct"]]
    if not failed.empty:
        print("Failed questions:")
        for row in failed.itertuples(index=False):
            print(f"- {row.question} — {row.failure_reason}")
    write_readme_report()

if __name__ == "__main__":
    main()
