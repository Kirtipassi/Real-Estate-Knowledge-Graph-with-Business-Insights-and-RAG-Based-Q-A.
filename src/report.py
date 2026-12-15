"""Write the README's interview-ready results from actual output files only."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from src.pipeline import DB_PATH, ROOT

START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"


def money(value: float) -> str:
    return f"INR {value:,.0f}"


def results_markdown() -> str:
    with sqlite3.connect(DB_PATH) as conn:
        top_locality = pd.read_sql_query("SELECT locality, COUNT(*) AS listings, AVG(price_inr) AS average_price FROM listings GROUP BY locality ORDER BY listings DESC LIMIT 1", conn).iloc[0]
        top_seller = pd.read_sql_query("SELECT builder_or_agent, COUNT(*) AS listings FROM listings GROUP BY builder_or_agent ORDER BY listings DESC LIMIT 1", conn).iloc[0]
        pricey = pd.read_sql_query("SELECT locality, AVG(price_per_sqft) AS price_per_sqft FROM listings GROUP BY locality ORDER BY price_per_sqft DESC LIMIT 1", conn).iloc[0]
    text = f"""{START}
### Three data-backed business insights

1. **Prioritize {top_locality.locality}:** it has **{int(top_locality.listings):,} listings**, the most in the cleaned dataset, with an average listed price of **{money(top_locality.average_price)}**. Sales should prioritize inventory acquisition and seller outreach there because the largest visible supply creates the biggest immediate lead pool.
2. **Engage {top_seller.builder_or_agent}:** this project/seller proxy appears in **{int(top_seller.listings):,} listings**, the most of any entity in the source. The partnerships team should validate the entity's identity and approach it for a listing or data-quality relationship.
3. **Segment {pricey.locality} as premium:** its average listed price is **INR {pricey.price_per_sqft:,.2f} per sq ft**, the highest locality-level figure in the cleaned data. The business team should test premium-placement or high-intent buyer campaigns there.

### Example RAG question and answer

Run `python main.py --question "How many listings are in {top_locality.locality}?"` after setting `GEMINI_API_KEY`. The program prints the three retrieved facts and Gemini's evidence-bound answer; it never fabricates an answer in this README.

### RAG evaluation accuracy

"""
    result_path = ROOT / "evaluation" / "rag_evaluation_results.csv"
    if result_path.exists():
        results = pd.read_csv(result_path)
        total = len(results)
        correct = int(results["correct"].sum())
        failures = results.loc[~results["correct"].astype(bool), "question"].tolist()
        text += f"The real run scored **{correct}/{total} ({(100 * correct / total):.2f}%)**. Failed questions: "
        text += ", ".join(failures) if failures else "none."
    else:
        text += "Not run yet. After setting the Gemini key, run `python evaluation/evaluate_rag.py` and then `python -m src.report`; this replaces this line with the real score and failed questions."
    return text + f"\n{END}"


def main() -> None:
    readme = ROOT / "README.md"
    original = readme.read_text(encoding="utf-8")
    if START not in original or END not in original:
        raise ValueError("README result markers are missing.")
    before = original.split(START)[0]
    after = original.split(END)[1]
    readme.write_text(before + results_markdown() + after, encoding="utf-8")
    print("README updated from the real database and evaluation output.")


if __name__ == "__main__":
    main()
