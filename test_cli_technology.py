"""
test_cli_technology.py
======================
Integration test: load the Technology dataset and run the
required queries through the full pipeline (Spark → index → search → rank).

Run with:
    python test_cli_technology.py

Adjust TECH_DATASET_PATH if the folder is in a different location.
"""

import sys
import os
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from document_loader import load_documents, get_doc_texts
from positional_index import build_index, get_vocabulary, get_all_doc_ids, format_index_for_display
from calculations import compute_all
from query_parser import parse_query, describe_query
from retrieval import execute_query
from ranking import rank_documents

# ── Path to the Technology dataset ────────────────────────────────────────────
TECH_DATASET_PATH = r"C:\Users\abdel\OneDrive\Desktop\Technology_Dataset"


def sep(title=""):
    print()
    print("=" * 70)
    if title:
        print(f"  {title}")
        print("=" * 70)


def run_query(query_str, index, calc, documents):
    sep(f"QUERY: {query_str}")
    parsed = parse_query(query_str)
    print(f"  Type       : {parsed['type']}")
    print(f"  Description: {describe_query(parsed)}")

    if parsed["type"] == "ERROR":
        print(f"  ERROR: {parsed['error_message']}")
        return

    result = execute_query(parsed, index)
    if result["error"]:
        print(f"  Retrieval error: {result['error']}")
        return

    if not result["doc_ids"]:
        print("  No matching documents found.")
        return

    print(f"\n  Matched {len(result['doc_ids'])} document(s): {', '.join(result['doc_ids'])}")
    for doc_id in result["doc_ids"]:
        fname = documents[doc_id]["filename"] if doc_id in documents else doc_id
        match_info = result["matches"].get(doc_id, {})
        if parsed["type"] == "SINGLE_TERM":
            tf = match_info.get("tf", 0)
            pos = match_info.get("positions", [])
            print(f"    {doc_id} ({fname}): TF={tf}, positions={pos[:5]}{'...' if len(pos)>5 else ''}")
        elif parsed["type"] == "PHRASE":
            starts = match_info.get("start_positions", [])
            print(f"    {doc_id} ({fname}): phrase starts at {starts}")
        elif parsed["type"] == "BOOLEAN_AND":
            p1 = match_info.get("phrase1", {}).get("start_positions", [])
            p2 = match_info.get("phrase2", {}).get("start_positions", [])
            print(f"    {doc_id} ({fname}): phrase1 at {p1}, phrase2 at {p2}")
        elif parsed["type"] == "BOOLEAN_AND_NOT":
            p1 = match_info.get("phrase1", {}).get("start_positions", [])
            print(f"    {doc_id} ({fname}): phrase at {p1}")

    ranked = rank_documents(parsed, result["doc_ids"], calc["norm_tfidf"], index, calc["N"])
    print(f"\n  Ranked results (cosine similarity, highest first):")
    for i, item in enumerate(ranked, 1):
        doc_id = item["doc_id"]
        sim = item["similarity"]
        fname = documents[doc_id]["filename"] if doc_id in documents else doc_id
        print(f"    #{i:2d} {doc_id} ({fname}) — similarity = {sim:.6f}")


def run():
    sep("STEP 1: Load Technology Dataset")
    if not os.path.exists(TECH_DATASET_PATH):
        print(f"  ERROR: Dataset folder not found: {TECH_DATASET_PATH}")
        print("  Please update TECH_DATASET_PATH in this script.")
        sys.exit(1)

    documents, warnings, errors = load_documents(TECH_DATASET_PATH)
    for w in warnings:
        print(f"  [WARNING] {w}")
    for e in errors:
        print(f"  [ERROR] {e}")

    if not documents:
        print("  No documents loaded.")
        sys.exit(1)

    print(f"\n  Loaded {len(documents)} document(s):")
    for doc_id, info in sorted(documents.items(), key=lambda x: int(x[0][1:])):
        print(f"    {doc_id:4s} — {info['filename']}")

    doc_texts = get_doc_texts(documents)

    sep("STEP 2: Build Positional Index (via PySpark)")
    index, spark_error = build_index(doc_texts)
    if spark_error:
        print(f"  SPARK ERROR: {spark_error}")
        sys.exit(1)

    doc_ids = get_all_doc_ids(index)
    vocabulary = get_vocabulary(index)

    print(f"\n  Vocabulary: {len(vocabulary)} unique terms")
    print(f"  Documents : {len(doc_ids)}")

    # Show sample index entries
    print("\n  Sample index entries (first 15 terms):")
    sample_terms = sorted(vocabulary)[:15]
    for term in sample_terms:
        postings = index[term]
        strs = [f"{d}:{index[term][d][:2]}" for d in sorted(postings.keys())]
        print(f"    {term:20s} → {', '.join(strs)}")

    sep("STEP 3: Compute TF, DF, IDF, TF-IDF, Lengths, Normalization")
    calc = compute_all(index, doc_ids)
    N = calc["N"]
    print(f"\n  N = {N} documents")

    # Show metrics table (first 15 terms)
    print(f"\n  {'Term':<22} {'DF':>4} {'IDF':>8}  TF per document")
    print(f"  {'-'*22} {'-'*4} {'-'*8}  {'-'*20}")
    for term in sorted(vocabulary)[:20]:
        df_v = calc["df"].get(term, 0)
        idf_v = calc["idf"].get(term, 0.0)
        tf_parts = [f"{d}:{calc['tf'][term].get(d,0)}" for d in doc_ids if calc["tf"][term].get(d, 0) > 0]
        print(f"  {term:<22} {df_v:>4} {idf_v:>8.4f}  {', '.join(tf_parts)}")

    print(f"\n  Document vector lengths:")
    for doc_id in doc_ids:
        length = calc["lengths"].get(doc_id, 0.0)
        fname = documents[doc_id]["filename"]
        print(f"    {doc_id} ({fname}): {length:.6f}")

    # ── Run the required queries ──────────────────────────────────────────────
    queries = [
        "machine",
        '"machine learning"',
        '"data science"',
        '"machine learning" AND "data science"',
        '"machine learning" AND NOT "data science"',
    ]
    for q in queries:
        run_query(q, index, calc, documents)

    sep("DONE")
    print("  Technology dataset test complete.")
    print(f"  All 10 documents indexed, all 5 queries executed.")


if __name__ == "__main__":
    run()
