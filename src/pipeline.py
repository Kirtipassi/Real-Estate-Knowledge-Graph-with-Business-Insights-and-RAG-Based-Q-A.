"""Small, readable pipeline for the portfolio project.

Run this module through main.py. Every number is calculated from the downloaded
Kaggle file; no demonstration values are hard-coded.
"""
from __future__ import annotations

import json
import os
import pickle
import re
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
CHART_DIR = ROOT / "charts"
EVALUATION_DIR = ROOT / "evaluation"
DB_PATH = ROOT / "data" / "real_estate.db"
CHROMA_DIR = ROOT / "chroma_db"


def find_raw_file() -> Path:
    """Find the Kaggle CSV without assuming its exact file name."""
    files = list(RAW_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            "No CSV found. Download Kaggle dataset juhibhojani/house-price into data/raw/."
        )
    return max(files, key=lambda item: item.stat().st_size)


def first_existing(columns: pd.Index, choices: list[str]) -> str:
    """Return a matching source column, ignoring case and extra spaces."""
    normalized = {re.sub(r"\s+", " ", col).strip().lower(): col for col in columns}
    for choice in choices:
        if choice.lower() in normalized:
            return normalized[choice.lower()]
    raise ValueError(f"Could not find one of {choices}. Available columns: {list(columns)}")


def parse_indian_price(value: object) -> float | None:
    """Turn values such as '75 Lac' and '1.2 Cr' into INR."""
    if pd.isna(value):
        return None
    text = str(value).lower().replace(",", "")
    number = re.search(r"\d+(?:\.\d+)?", text)
    if not number:
        return None
    amount = float(number.group())
    if "crore" in text or re.search(r"\bcr\b", text):
        return amount * 10_000_000
    if "lac" in text or "lakh" in text or re.search(r"\blk\b", text):
        return amount * 100_000
    return amount


def parse_area_sqft(value: object) -> float | None:
    """Convert sqft, square yards, and square metres to square feet."""
    if pd.isna(value):
        return None
    text = str(value).lower().replace(",", "")
    match = re.search(r"\d+(?:\.\d+)?", text)
    if not match:
        return None
    area = float(match.group())
    if "sqyd" in text or "yard" in text:
        return area * 9
    if "sqm" in text or "metre" in text or "meter" in text:
        return area * 10.7639
    return area


def clean_locality(value: object) -> str | None:
    """Standardize whitespace and spelling/case variants without inventing locations."""
    if pd.isna(value):
        return None
    locality = re.sub(r"\s+", " ", str(value)).strip().title()
    # The mapping is intentionally small and only collapses obvious city spelling variants.
    replacements = {"Bengaluru": "Bangalore", "Bengalooru": "Bangalore"}
    return replacements.get(locality, locality) or None


def clean_data() -> pd.DataFrame:
    """Load, select required fields, remove incomplete rows and create clean columns."""
    raw = pd.read_csv(find_raw_file(), low_memory=False)
    price_col = first_existing(raw.columns, ["Amount(in rupees)", "Price (in rupees)", "Price"])
    locality_col = first_existing(raw.columns, ["location", "Locality", "Location"])
    area_col = first_existing(raw.columns, ["Carpet Area", "Super Area", "Area"])
    # Society is the dataset's available project/seller-like entity, not a verified builder name.
    entity_col = first_existing(raw.columns, ["Society", "Project", "Builder", "Agent"])
    clean = pd.DataFrame({
        "source_listing_id": range(1, len(raw) + 1),
        "price_inr": raw[price_col].map(parse_indian_price),
        "locality": raw[locality_col].map(clean_locality),
        "area_sqft": raw[area_col].map(parse_area_sqft),
        "builder_or_agent": raw[entity_col].astype("string").str.strip(),
    })
    clean["builder_or_agent"] = clean["builder_or_agent"].replace({"": pd.NA, "nan": pd.NA})
    clean = clean.dropna(subset=["price_inr", "locality", "area_sqft", "builder_or_agent"])
    clean = clean[(clean.price_inr > 0) & (clean.area_sqft > 0)].copy()
    clean["price_per_sqft"] = clean.price_inr / clean.area_sqft
    clean["price_range"] = pd.cut(
        clean.price_inr,
        bins=[0, 5_000_000, 10_000_000, 20_000_000, float("inf")],
        labels=["Under 50L", "50L-1Cr", "1Cr-2Cr", "Above 2Cr"],
        right=False,
    ).astype(str)
    clean = clean.drop_duplicates(subset=["price_inr", "locality", "area_sqft", "builder_or_agent"])
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_csv(PROCESSED_DIR / "cleaned_listings.csv", index=False)
    return clean


def load_sqlite(clean: pd.DataFrame) -> None:
    """Replace the local analysis table so reruns are reproducible."""
    with sqlite3.connect(DB_PATH) as conn:
        clean.to_sql("listings", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_locality ON listings(locality)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_entity ON listings(builder_or_agent)")


SQL_QUERIES = {
    "average_price_per_locality": """SELECT locality, COUNT(*) AS listings, ROUND(AVG(price_inr), 2) AS average_price_inr FROM listings GROUP BY locality ORDER BY average_price_inr DESC""",
    "listings_per_builder": """SELECT builder_or_agent, COUNT(*) AS listings FROM listings GROUP BY builder_or_agent ORDER BY listings DESC""",
    "top_5_localities": """SELECT locality, COUNT(*) AS listings FROM listings GROUP BY locality ORDER BY listings DESC LIMIT 5""",
    "price_per_sqft_by_locality": """SELECT locality, ROUND(AVG(price_per_sqft), 2) AS average_price_per_sqft FROM listings GROUP BY locality ORDER BY average_price_per_sqft DESC""",
    "builders_in_top_5_localities": """WITH top_localities AS (SELECT locality FROM listings GROUP BY locality ORDER BY COUNT(*) DESC LIMIT 5) SELECT builder_or_agent, COUNT(*) AS listings FROM listings WHERE locality IN (SELECT locality FROM top_localities) GROUP BY builder_or_agent ORDER BY listings DESC""",
    "price_range_share": """SELECT price_range, COUNT(*) AS listings, ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM listings), 2) AS share_percent FROM listings GROUP BY price_range ORDER BY listings DESC""",
}


def run_metrics() -> dict[str, pd.DataFrame]:
    """Run the six requested SQL queries and save each result as a CSV."""
    EVALUATION_DIR.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        metrics = {name: pd.read_sql_query(sql, conn) for name, sql in SQL_QUERIES.items()}
    for name, frame in metrics.items():
        frame.to_csv(EVALUATION_DIR / f"{name}.csv", index=False)
    return metrics


def build_graph(clean: pd.DataFrame) -> nx.Graph:
    """Create Listing--Builder/Agent and Listing--Locality relationships."""
    graph = nx.Graph()
    for row in clean.itertuples(index=False):
        listing = f"listing:{row.source_listing_id}"
        builder = f"builder:{row.builder_or_agent}"
        locality = f"locality:{row.locality}"
        graph.add_node(listing, node_type="Listing", price_inr=row.price_inr)
        graph.add_node(builder, node_type="BuilderOrAgent")
        graph.add_node(locality, node_type="Locality")
        graph.add_edge(listing, builder, relation="LISTED_BY")
        graph.add_edge(listing, locality, relation="IN_LOCALITY")
    with open(PROCESSED_DIR / "knowledge_graph.gpickle", "wb") as handle:
        pickle.dump(graph, handle)
    return graph


def graph_examples(graph: nx.Graph, metrics: dict[str, pd.DataFrame]) -> list[str]:
    """Return three real, small examples that can be printed for an interview demo."""
    locality = metrics["top_5_localities"].iloc[0]["locality"]
    listings = [n for n in graph.neighbors(f"locality:{locality}") if n.startswith("listing:")]
    entities = sorted({neighbor.removeprefix("builder:") for item in listings for neighbor in graph.neighbors(item) if neighbor.startswith("builder:")})
    entity = metrics["listings_per_builder"].iloc[0]["builder_or_agent"]
    entity_listings = [n for n in graph.neighbors(f"builder:{entity}") if n.startswith("listing:")]
    entity_localities = sorted({neighbor.removeprefix("locality:") for item in entity_listings for neighbor in graph.neighbors(item) if neighbor.startswith("locality:")})
    return [
        f"Builders/agents active in {locality}: {entities[:10]}",
        f"Localities served by {entity}: {entity_localities[:10]}",
        f"Listings connected to {locality}: {len(listings)}",
    ]


def make_charts(metrics: dict[str, pd.DataFrame]) -> None:
    """Save three uncomplicated charts; only show top 10 to keep labels readable."""
    CHART_DIR.mkdir(exist_ok=True)
    plots = [
        ("top_5_localities", "locality", "listings", "Top localities by listing count", "top_localities.png"),
        ("listings_per_builder", "builder_or_agent", "listings", "Top projects/sellers by listing count", "top_builders.png"),
        ("price_range_share", "price_range", "share_percent", "Listing share by price range (%)", "price_range_share.png"),
    ]
    for key, x, y, title, filename in plots:
        frame = metrics[key].head(10)
        plt.figure(figsize=(10, 5))
        plt.bar(frame[x].astype(str), frame[y])
        plt.xticks(rotation=35, ha="right")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(CHART_DIR / filename, dpi=150)
        plt.close()


def create_facts(metrics: dict[str, pd.DataFrame]) -> list[dict[str, str]]:
    """Make one compact fact for every locality and project/seller."""
    locality = metrics["average_price_per_locality"].merge(
        metrics["price_per_sqft_by_locality"], on="locality", how="left"
    )
    facts = []
    for row in locality.itertuples(index=False):
        facts.append({"id": f"locality::{row.locality}", "text": f"Locality {row.locality} has {row.listings} listings, an average listed price of INR {row.average_price_inr:.0f}, and average price per square foot of INR {row.average_price_per_sqft:.2f}."})
    with sqlite3.connect(DB_PATH) as conn:
        builder_localities = pd.read_sql_query("SELECT builder_or_agent, locality, COUNT(*) AS count FROM listings GROUP BY builder_or_agent, locality", conn)
    for row in metrics["listings_per_builder"].itertuples(index=False):
        top = builder_localities[builder_localities.builder_or_agent == row.builder_or_agent].sort_values("count", ascending=False).head(3)
        places = ", ".join(f"{x.locality} ({x.count})" for x in top.itertuples(index=False))
        facts.append({"id": f"builder::{row.builder_or_agent}", "text": f"Project or seller {row.builder_or_agent} has {row.listings} listings. Its top localities are {places}."})
    (PROCESSED_DIR / "facts.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
    return facts


def create_embeddings(facts: list[dict[str, str]]) -> None:
    """Embed facts locally and persist them in ChromaDB."""
    from chromadb import PersistentClient
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    vectors = model.encode([fact["text"] for fact in facts], show_progress_bar=True).tolist()
    client = PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection("real_estate_facts")
    except Exception:
        pass
    collection = client.create_collection("real_estate_facts", metadata={"hnsw:space": "cosine"})
        # ChromaDB has a maximum batch size, so save facts in small groups.
    batch_size = 1000
    for start in range(0, len(facts), batch_size):
        batch = facts[start:start + batch_size]
        collection.add(
            ids=[fact["id"] for fact in batch],
            documents=[fact["text"] for fact in batch],
            embeddings=vectors[start:start + batch_size],
        )

def answer_question(question: str, limit: int = 3) -> tuple[str, list[str]]:
    """Retrieve three facts and ask Gemini to answer strictly from them."""
    from chromadb import PersistentClient
    from google import genai
    from sentence_transformers import SentenceTransformer
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise EnvironmentError("Set GEMINI_API_KEY in your environment or .env file.")
    embedding = SentenceTransformer("all-MiniLM-L6-v2").encode([question]).tolist()
    collection = PersistentClient(path=str(CHROMA_DIR)).get_collection("real_estate_facts")
        # Retrieve semantic matches, then ensure an exact locality mentioned
    # in the question is included when that fact exists in ChromaDB.
    result = collection.query(query_embeddings=embedding, n_results=20)
    semantic_facts = result["documents"][0]

    all_facts = json.loads((PROCESSED_DIR / "facts.json").read_text(encoding="utf-8"))
    matching_ids = [
        item["id"]
        for item in all_facts
        if item["id"].startswith("locality::")
        and item["id"].split("::", 1)[1].lower() in question.lower()
    ]
    exact_facts = collection.get(ids=matching_ids)["documents"] if matching_ids else []
    facts = (exact_facts + [fact for fact in semantic_facts if fact not in exact_facts])[:limit]
    
    prompt = f"""Answer the question using only the supplied facts. Do not use outside knowledge or calculate unstated values. If the facts do not contain the answer, reply exactly: I do not know based on the retrieved facts.\n\nFacts:\n- """ + "\n- ".join(facts) + f"\n\nQuestion: {question}"
    client = genai.Client(api_key=key)
    response = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    return response.text.strip(), facts
