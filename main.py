"""Command-line entry point. Works locally and in a Google Colab cell."""
import argparse
import os
from dotenv import load_dotenv
from src.pipeline import (answer_question, build_graph, clean_data, create_embeddings,
    create_facts, graph_examples, load_sqlite, make_charts, run_metrics)
from src.report import main as write_report

load_dotenv()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["clean", "metrics", "graph", "charts", "embeddings", "all"], default="all")
    parser.add_argument("--question", help="Ask the RAG system after embeddings exist.")
    args = parser.parse_args()
    if args.question:
        answer, facts = answer_question(args.question)
        print("Retrieved facts:\n- " + "\n- ".join(facts))
        print("\nGemini answer:\n" + answer)
        return
    clean = clean_data()
    print(f"CLEANING: {len(clean):,} valid, deduplicated listings saved.")
    load_sqlite(clean)
    if args.step == "clean": return
    metrics = run_metrics()
    print("SQL METRICS: six query result CSVs saved in evaluation/.")
    if args.step == "metrics": return
    graph = build_graph(clean)
    print(f"GRAPH: {graph.number_of_nodes():,} nodes and {graph.number_of_edges():,} edges.")
    print("GRAPH EXAMPLES:\n- " + "\n- ".join(graph_examples(graph, metrics)))
    if args.step == "graph": return
    make_charts(metrics)
    print("CHARTS: three PNG files saved in charts/.")
    if args.step == "charts": return
    write_report()
    facts = create_facts(metrics)
    create_embeddings(facts)
    print(f"EMBEDDINGS: {len(facts):,} facts stored in ChromaDB.")

if __name__ == "__main__": main()
