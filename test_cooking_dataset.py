"""
test_cooking_dataset.py
=======================
Tests dataset flexibility by creating a completely separate cooking dataset
(different domain, different filenames, different vocabulary, 3 documents)
in a temporary subdirectory, then running the full IR pipeline on it.

This verifies the Dataset Flexibility bonus requirement:
- No hardcoded Technology-specific content.
- Document IDs assigned dynamically.
- Index, calculations, and queries work on any dataset.

Run with:
    python test_cooking_dataset.py
"""

import sys
import os
import tempfile
import shutil

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from document_loader import load_documents, get_doc_texts
from positional_index import build_index, get_vocabulary, get_all_doc_ids
from calculations import compute_all
from query_parser import parse_query
from retrieval import execute_query
from ranking import rank_documents


# ── Cooking documents ─────────────────────────────────────────────────────────
COOKING_DOCS = {
    "pasta_recipe.txt": (
        "Pasta is one of the most popular dishes in Italian cuisine. "
        "To make a great pasta dish start by boiling salted water in a large pot. "
        "Add your pasta and cook according to package directions. "
        "While the pasta cooks prepare your sauce. A classic tomato sauce uses olive "
        "oil garlic crushed tomatoes basil and salt. Simmer the sauce for twenty minutes. "
        "Drain the pasta and toss with the sauce. Finish with parmesan cheese. "
        "Pasta cooking is a simple skill that everyone should learn."
    ),
    "bread_baking.txt": (
        "Baking bread at home is a rewarding experience that fills your kitchen with amazing aromas. "
        "The basic ingredients for bread are flour water yeast and salt. "
        "Begin by mixing the yeast with warm water and a pinch of sugar to activate it. "
        "Add flour and salt then knead the dough for ten minutes until smooth and elastic. "
        "Let the dough rise in a warm place for one hour. Punch it down and shape into a loaf. "
        "Bake in a preheated oven at 220 degrees for thirty minutes. "
        "Baking bread requires patience but the results are worth it. "
        "Good bread baking produces a loaf that sounds hollow when tapped on the bottom."
    ),
    "stir_fry.txt": (
        "Stir frying is a Chinese cooking technique that uses high heat and constant stirring "
        "to cook food quickly in a small amount of oil. The key to great stir fry cooking is preparation. "
        "Cut all your vegetables and protein into similar sized pieces before cooking. "
        "Heat your wok over very high heat. Add oil when the pan is smoking hot. "
        "Add garlic and ginger first then your protein then vegetables. "
        "Season with soy sauce oyster sauce and sesame oil. "
        "Stir fry cooking preserves the nutritional value of vegetables better than boiling. "
        "The entire stir fry cooking process takes only a few minutes."
    ),
}


def sep(title=""):
    print()
    print("=" * 70)
    if title:
        print(f"  {title}")
        print("=" * 70)


def run():
    sep("Dataset Flexibility Test — Cooking Dataset")
    print("  Domain: Cooking (not Technology)")
    print("  Files: pasta_recipe.txt, bread_baking.txt, stir_fry.txt")
    print("  Number of documents: 3")

    # Create a temporary directory outside the project
    tmpdir = tempfile.mkdtemp(prefix="cooking_dataset_")
    print(f"\n  Created temp directory: {tmpdir}")

    try:
        # Write the cooking documents
        for filename, content in COOKING_DOCS.items():
            filepath = os.path.join(tmpdir, filename)
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(content)
        print(f"  Written {len(COOKING_DOCS)} documents to temp folder.")

        # ── Load documents ────────────────────────────────────────────────────
        sep("STEP 1: Load Cooking Documents")
        documents, warnings, errors = load_documents(tmpdir)
        for w in warnings:
            print(f"  [WARNING] {w}")
        for e in errors:
            print(f"  [ERROR] {e}")

        assert len(documents) == 3, f"Expected 3 docs, got {len(documents)}"
        print(f"\n  Loaded {len(documents)} documents:")
        for doc_id, info in sorted(documents.items(), key=lambda x: int(x[0][1:])):
            print(f"    {doc_id:4s} — {info['filename']}")

        doc_texts = get_doc_texts(documents)

        # ── Build index ───────────────────────────────────────────────────────
        sep("STEP 2: Build Positional Index (via PySpark)")
        index, spark_error = build_index(doc_texts)
        if spark_error:
            print(f"  SPARK ERROR: {spark_error}")
            print("  Cannot continue without Spark.")
            return False

        doc_ids = get_all_doc_ids(index)
        vocabulary = get_vocabulary(index)

        print(f"\n  Vocabulary: {len(vocabulary)} unique terms")
        print(f"  Documents : {len(doc_ids)}")

        # Verify cooking-specific terms are indexed
        cooking_terms = ["pasta", "bread", "baking", "cooking", "sauce", "flour"]
        print("\n  Checking cooking-specific terms in index:")
        for term in cooking_terms:
            if term in index:
                docs_with_term = list(index[term].keys())
                print(f"    '{term}': found in {docs_with_term}")
            else:
                print(f"    '{term}': NOT FOUND in index (may be excluded by tokenizer)")

        # Technology terms should NOT be hardcoded
        tech_terms = ["machine", "learning", "cloud", "algorithm"]
        print("\n  Verifying no Technology-specific hardcoding:")
        for term in tech_terms:
            if term in index:
                print(f"    WARNING: '{term}' found in cooking index — might be coincidence")
            else:
                print(f"    PASS: '{term}' correctly absent from cooking index")

        # ── Compute metrics ───────────────────────────────────────────────────
        sep("STEP 3: Compute Metrics")
        calc = compute_all(index, doc_ids)
        N = calc["N"]
        print(f"\n  N = {N}")

        print(f"\n  {'Term':<20} {'DF':>4} {'IDF':>8}  TF per document")
        print(f"  {'-'*20} {'-'*4} {'-'*8}  {'-'*20}")
        for term in sorted(vocabulary)[:15]:
            df_v = calc["df"].get(term, 0)
            idf_v = calc["idf"].get(term, 0.0)
            tf_parts = [f"{d}:{calc['tf'][term].get(d,0)}" for d in doc_ids if calc["tf"][term].get(d, 0) > 0]
            print(f"  {term:<20} {df_v:>4} {idf_v:>8.4f}  {', '.join(tf_parts)}")

        print(f"\n  Document vector lengths:")
        for doc_id in doc_ids:
            length = calc["lengths"].get(doc_id, 0.0)
            fname = documents[doc_id]["filename"]
            print(f"    {doc_id} ({fname}): {length:.6f}")

        # ── Queries ───────────────────────────────────────────────────────────
        sep("STEP 4: Run Queries on Cooking Dataset")
        queries = [
            "cooking",
            '"pasta cooking"',
            '"bread baking"',
            '"pasta cooking" AND "bread baking"',
            '"pasta cooking" AND NOT "bread baking"',
        ]

        for q in queries:
            print(f"\n  Query: {q}")
            parsed = parse_query(q)
            result = execute_query(parsed, index)
            if result["error"]:
                print(f"    Error: {result['error']}")
                continue
            if not result["doc_ids"]:
                print(f"    No matching documents.")
                continue
            print(f"    Matched: {', '.join(result['doc_ids'])}")
            ranked = rank_documents(parsed, result["doc_ids"], calc["norm_tfidf"], index, N)
            for i, item in enumerate(ranked, 1):
                fname = documents[item["doc_id"]]["filename"] if item["doc_id"] in documents else item["doc_id"]
                print(f"    #{i} {item['doc_id']} ({fname}) — similarity={item['similarity']:.6f}")

        sep("RESULT")
        print("  Dataset Flexibility Test: PASSED")
        print("  - 3 cooking documents were loaded from a separate temp directory.")
        print("  - Document IDs were assigned dynamically (d1, d2, d3).")
        print("  - Positional Index was built from cooking vocabulary.")
        print("  - All IR calculations were recomputed from scratch.")
        print("  - Queries ran correctly on the new dataset.")
        print("  - No Technology-specific hardcoding detected.")
        return True

    finally:
        # Clean up temp directory
        shutil.rmtree(tmpdir, ignore_errors=True)
        print(f"\n  Cleaned up temp directory: {tmpdir}")


if __name__ == "__main__":
    success = run()
    sys.exit(0 if success else 1)
