"""
main.py
=======
Command-line interface for the IR Search Engine.
Use this if you cannot run Streamlit or want to test from the terminal.

Usage:
    python main.py --folder "C:\\path\\to\\documents"
    python main.py --folder "C:\\path\\to\\documents" --query "machine learning"
    python main.py --folder "C:\\path\\to\\documents" --query '"machine learning" AND "data science"'
"""

import argparse
import sys
import math

from document_loader import load_documents, get_doc_texts
from positional_index import build_index, get_vocabulary, get_all_doc_ids, format_index_for_display
from calculations import compute_all
from query_parser import parse_query, describe_query
from retrieval import execute_query
from ranking import rank_documents


def print_separator(char="=", width=70):
    print(char * width)


def print_section(title: str):
    print()
    print_separator()
    print(f"  {title}")
    print_separator()


def run(folder_path: str, query_str: str | None = None, show_full_index: bool = False):
    """Main CLI workflow."""

    # ── Load documents ────────────────────────────────────────────────────────
    print_section("STEP 1 — Loading Documents")
    documents, warnings, errors = load_documents(folder_path)

    for w in warnings:
        print(f"  [WARNING] {w}")
    for e in errors:
        print(f"  [ERROR] {e}")

    if not documents:
        print("  No documents loaded. Exiting.")
        sys.exit(1)

    print(f"\n  Successfully loaded {len(documents)} document(s):")
    for doc_id, info in sorted(documents.items(), key=lambda x: int(x[0][1:])):
        print(f"    {doc_id:4s} — {info['filename']}")

    doc_texts = get_doc_texts(documents)

    # ── Build Positional Index ────────────────────────────────────────────────
    print_section("STEP 2 — Building Positional Index (via PySpark)")
    index, spark_error = build_index(doc_texts)

    if spark_error:
        print(f"  [SPARK ERROR] {spark_error}")
        sys.exit(1)

    doc_ids = get_all_doc_ids(index)
    vocabulary = get_vocabulary(index)

    print(f"\n  Index built successfully.")
    print(f"  Vocabulary size : {len(vocabulary)} unique terms")
    print(f"  Documents indexed: {len(doc_ids)}")

    if show_full_index:
        print("\n  Positional Index:")
        print(format_index_for_display(index))

    # ── Compute all metrics ───────────────────────────────────────────────────
    print_section("STEP 3 — Computing TF, DF, IDF, TF-IDF, Normalization")
    calc = compute_all(index, doc_ids)
    N = calc["N"]

    print(f"\n  N (documents) = {N}")
    print(f"\n  {'Term':<20} {'DF':>5} {'IDF':>8}  {'TF per doc'}")
    print(f"  {'-'*20} {'-'*5} {'-'*8}  {'-'*20}")

    for term in sorted(vocabulary)[:30]:  # Show first 30 terms
        df_v = calc["df"].get(term, 0)
        idf_v = calc["idf"].get(term, 0.0)
        tf_per_doc = {d: calc["tf"][term].get(d, 0) for d in doc_ids}
        tf_str = "  ".join(f"{d}:{v}" for d, v in tf_per_doc.items() if v > 0)
        print(f"  {term:<20} {df_v:>5} {idf_v:>8.4f}  {tf_str}")

    if len(vocabulary) > 30:
        print(f"  ... ({len(vocabulary) - 30} more terms)")

    print(f"\n  Document vector lengths:")
    for doc_id in doc_ids:
        length = calc["lengths"].get(doc_id, 0.0)
        print(f"    {doc_id}: {length:.4f}")

    # ── Query processing ──────────────────────────────────────────────────────
    if query_str:
        queries_to_run = [query_str]
    else:
        # Interactive mode
        print_section("STEP 4 — Query Processing")
        print("  Enter a query (or 'quit' to exit).")
        print("  Examples:")
        print("    machine")
        print('    "machine learning"')
        print('    "machine learning" AND "data science"')
        print('    "machine learning" AND NOT "data science"')
        queries_to_run = []
        while True:
            try:
                q = input("\n  Query: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in ("quit", "exit", "q"):
                break
            if q:
                queries_to_run.append(q)
                # Run one query then ask again
                _run_single_query(q, index, calc, documents, doc_ids)

        return

    for q in queries_to_run:
        _run_single_query(q, index, calc, documents, doc_ids)


def _run_single_query(query_str: str, index: dict, calc: dict, documents: dict, doc_ids: list):
    print_section(f"QUERY: {query_str}")

    parsed = parse_query(query_str)
    print(f"  Type       : {parsed['type']}")
    print(f"  Description: {describe_query(parsed)}")

    if parsed["type"] == "ERROR":
        print(f"  Error: {parsed.get('error_message', '')}")
        return

    result = execute_query(parsed, index)

    if result["error"]:
        print(f"  Retrieval error: {result['error']}")
        return

    if not result["doc_ids"]:
        print("  No matching documents found.")
        return

    print(f"\n  Matching documents: {', '.join(result['doc_ids'])}")

    # Show match details
    for doc_id in result["doc_ids"]:
        match_info = result["matches"].get(doc_id, {})
        filename = documents[doc_id]["filename"] if doc_id in documents else doc_id

        if parsed["type"] == "SINGLE_TERM":
            tf = match_info.get("tf", 0)
            positions = match_info.get("positions", [])
            print(f"    {doc_id} ({filename}): TF={tf}, positions={positions}")

        elif parsed["type"] == "PHRASE":
            starts = match_info.get("start_positions", [])
            print(f"    {doc_id} ({filename}): phrase starts at {starts}")

        elif parsed["type"] in ("BOOLEAN_AND", "BOOLEAN_AND_NOT"):
            position_details = []
            for clause_number in range(len(parsed.get("operands", []))):
                clause_info = match_info.get(
                    f"clause{clause_number + 1}",
                    match_info.get(f"phrase{clause_number + 1}", {}),
                )
                positions = clause_info.get("start_positions", [])
                position_details.append(f"clause {clause_number + 1} at {positions}")
            print(f"    {doc_id} ({filename}): " + "; ".join(position_details))

    # Rank results
    ranked = rank_documents(parsed, result["doc_ids"], calc["norm_tfidf"], index, calc["N"])

    print(f"\n  Ranked results (by cosine similarity):")
    for i, item in enumerate(ranked, 1):
        doc_id = item["doc_id"]
        sim = item["similarity"]
        filename = documents[doc_id]["filename"] if doc_id in documents else doc_id
        print(f"    #{i} {doc_id} ({filename}) — similarity = {sim:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="IR Search Engine — Command Line Interface",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--folder", "-f",
        required=True,
        help="Path to the folder containing documents.",
    )
    parser.add_argument(
        "--query", "-q",
        default=None,
        help=(
            'Query string to search. If omitted, runs in interactive mode.\n'
            'Examples:\n'
            '  --query machine\n'
            '  --query "machine learning"\n'
            '  --query \'"machine learning" AND "data science"\''
        ),
    )
    parser.add_argument(
        "--show-index",
        action="store_true",
        help="Print the full positional index after building it.",
    )
    args = parser.parse_args()
    run(args.folder, args.query, args.show_index)
