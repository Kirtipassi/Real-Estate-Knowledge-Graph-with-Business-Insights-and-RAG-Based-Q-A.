# Real Estate Knowledge Graph with Business Insights and RAG-Based Q&A

A beginner-friendly Python portfolio project for a Business Analyst role. It turns real Indian property listings into SQL metrics, a NetworkX knowledge graph, three charts, and a retrieval-augmented Q&A system.

## Dataset

This project uses Kaggle's [House Price dataset by Juhi Bhojani](https://www.kaggle.com/datasets/juhibhojani/house-price): Indian MagicBricks property listings (about 187,000 source rows). The dataset has price, location, area, and a `Society` field. Since it has no verified individual builder or agent column, this project labels `Society` honestly as **project/seller (builder_or_agent)**; it must not be presented as a confirmed builder name in an interview.

Download it after installing Python and the dependencies:

```bash
kaggle datasets download -d juhibhojani/house-price -p data/raw --unzip
```

Or download the ZIP on Kaggle, unzip it, and put its CSV in `data/raw/`. The raw data is excluded from Git because of its size and source licence.

## Folder structure

```
data/raw/              # downloaded Kaggle CSV (ignored)
data/processed/        # cleaned CSV, facts, graph (ignored except placeholders)
src/pipeline.py        # cleaning, SQL, graph, charts, embeddings, Gemini RAG
evaluation/            # SQL metrics and RAG evaluation outputs
charts/                # three generated PNG charts
main.py                # simple command-line runner
```

## Run locally or in Google Colab

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
kaggle datasets download -d juhibhojani/house-price -p data/raw --unzip
python main.py --step all
```

For Google Colab, upload the downloaded CSV to `data/raw/`, run `!pip install -r requirements.txt`, then run `!python main.py --step all`. The first embedding run downloads the `all-MiniLM-L6-v2` model.

Set the Gemini key only in the environment before RAG/evaluation:

```bash
# PowerShell
$env:GEMINI_API_KEY = "your-key-here"
python main.py --question "How many listings are in a locality?"
python evaluation/evaluate_rag.py
```

The key is never put in source code, the README, or Git.

## What each step does

1. **Cleaning:** Pandas converts Indian price text into INR, normalizes spaces/case in localities, parses area to square feet, removes incomplete/invalid rows, and removes duplicate listings.
2. **SQLite:** The cleaned data goes into the `listings` table. Six saved SQL results cover average locality price, listing count by project/seller, top localities, price/sq ft, leading project/sellers in the top localities, and price-band share.
3. **Knowledge graph:** Each `Listing` connects to one `BuilderOrAgent` (the project/seller proxy) and one `Locality`.

```text
BuilderOrAgent <- LISTED_BY - Listing - IN_LOCALITY -> Locality
```

4. **Charts:** Matplotlib saves top localities, top project/sellers, and price-range-share images.
5. **Facts and RAG:** One fact is made per locality and project/seller. sentence-transformers embeds them, ChromaDB stores them, then the three nearest facts are sent to Gemini with an instruction to say it does not know if evidence is absent.
6. **Evaluation:** `evaluate_rag.py` creates exactly 20 questions from SQL (two metrics for each of the ten most-listed localities), then saves answers, failures, and the honest score to `evaluation/rag_evaluation_results.csv`.

## Business insights, example Q&A, and accuracy

<!-- RESULTS:START -->
### Three data-backed business insights

1. **Prioritize Gurgaon:** it has **1,568 listings**, the most in the cleaned dataset, with an average listed price of **INR 28,663,782**. Sales should prioritize inventory acquisition and seller outreach there because the largest visible supply creates the biggest immediate lead pool.
2. **Engage Sushma Grande:** this project/seller proxy appears in **78 listings**, the most of any entity in the source. The partnerships team should validate the entity's identity and approach it for a listing or data-quality relationship.
3. **Segment Mysore as premium:** its average listed price is **INR 111,932.06 per sq ft**, the highest locality-level figure in the cleaned data. The business team should test premium-placement or high-intent buyer campaigns there.

### Example RAG question and answer

Run `python main.py --question "How many listings are in Gurgaon?"` after setting `GEMINI_API_KEY`. The program prints the three retrieved facts and Gemini's evidence-bound answer; it never fabricates an answer in this README.

### RAG evaluation accuracy

Not run yet. After setting the Gemini key, run `python evaluation/evaluate_rag.py` and then `python -m src.report`; this replaces this line with the real score and failed questions.
<!-- RESULTS:END -->

## Interview explanation

“I started with a large Indian property-listing dataset and made it analysis-ready in Pandas. I loaded the clean fields into SQLite, where I used SQL to find demand concentration, price levels, and project/seller presence. I also represented each listing as a graph relationship between a locality and the source's project/seller field. Finally, I converted the computed facts into embeddings. The Q&A layer retrieves only relevant facts before Gemini answers, and I measured it against twenty answers calculated directly in SQL. I clearly distinguish source data from calculated metrics and do not claim a project name is a verified builder when the source does not prove that.”
