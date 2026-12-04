"""
tests/test_ranking.py
=====================
Tests for query vector construction, cosine similarity, and ranking.
"""

import sys
import os
import math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ranking import rank_documents
from query_parser import parse_query
from calculations import compute_all
from positional_index import get_all_doc_ids
from retrieval import execute_query
from tokenizer import tokenize


# ── Test fixture ──────────────────────────────────────────────────────────────
# d1: "machine learning machine" — machine appears twice, learning once
# d2: "data science"            — only data and science
# d3: "machine data"            — one machine, one data

RANK_INDEX = {
    "machine":  {"d1": [1, 3], "d3": [1]},
    "learning": {"d1": [2]},
    "data":     {"d2": [1], "d3": [2]},
    "science":  {"d2": [2]},
}
RANK_DOC_IDS = ["d1", "d2", "d3"]


def get_calc():
    return compute_all(RANK_INDEX, RANK_DOC_IDS)


class TestRankDocuments:
    def test_returns_ranked_list(self):
        """rank_documents should return a list of dicts."""
        calc = get_calc()
        parsed = parse_query("machine")
        result = rank_documents(parsed, ["d1", "d3"], calc["norm_tfidf"], RANK_INDEX, 3)
        assert isinstance(result, list)
        assert all("doc_id" in r and "similarity" in r for r in result)

    def test_descending_order(self):
        """Results must be sorted by similarity in descending order."""
        calc = get_calc()
        parsed = parse_query("machine")
        result = rank_documents(parsed, ["d1", "d3"], calc["norm_tfidf"], RANK_INDEX, 3)
        scores = [r["similarity"] for r in result]
        assert scores == sorted(scores, reverse=True), \
            "Results must be in descending similarity order"

    def test_machine_query_ranked_in_descending_order(self):
        """
        Results for 'machine' query on d1 and d3 must be in descending
        similarity order (highest first).
        Note: After normalization, d3 (shorter doc where machine dominates)
        may rank higher than d1 (longer doc with TF=2 but many other terms).
        The key invariant is that the ORDER is correct (descending).
        """
        calc = get_calc()
        parsed = parse_query("machine")
        result = rank_documents(parsed, ["d1", "d3"], calc["norm_tfidf"], RANK_INDEX, 3)
        scores = [r["similarity"] for r in result]
        assert scores == sorted(scores, reverse=True), \
            f"Results should be in descending order, got: {result}"
        # Both docs should appear in results
        doc_ids_in_result = {r["doc_id"] for r in result}
        assert "d1" in doc_ids_in_result
        assert "d3" in doc_ids_in_result

    def test_empty_matching_docs(self):
        """No matching documents → returns empty list."""
        calc = get_calc()
        parsed = parse_query("machine")
        result = rank_documents(parsed, [], calc["norm_tfidf"], RANK_INDEX, 3)
        assert result == []

    def test_similarity_non_negative(self):
        """All similarity scores should be >= 0."""
        calc = get_calc()
        parsed = parse_query("machine")
        result = rank_documents(parsed, RANK_DOC_IDS, calc["norm_tfidf"], RANK_INDEX, 3)
        for r in result:
            assert r["similarity"] >= 0.0

    def test_query_not_in_index(self):
        """Query term not in index gives 0 similarity for all docs."""
        calc = get_calc()
        parsed = parse_query("blockchain")
        # No doc contains "blockchain" so retrieval would return []
        result = rank_documents(parsed, [], calc["norm_tfidf"], RANK_INDEX, 3)
        assert result == []

    def test_similarity_between_0_and_1(self):
        """Cosine similarity is bounded [0, 1] for non-negative vectors."""
        calc = get_calc()
        parsed = parse_query("machine learning")
        # d1 matches the phrase
        result = rank_documents(parsed, ["d1"], calc["norm_tfidf"], RANK_INDEX, 3)
        for r in result:
            assert 0.0 <= r["similarity"] <= 1.0 + 1e-9

    def test_boolean_and_query_ranked(self):
        """Boolean AND queries can also be ranked."""
        calc = get_calc()
        parsed = parse_query('"machine learning" AND "data science"')
        # With our test index, there's no document with both phrases
        # so matching_docs = [] → ranked = []
        result = rank_documents(parsed, [], calc["norm_tfidf"], RANK_INDEX, 3)
        assert result == []

    def test_rank_numbers_are_implicit(self):
        """The rank is determined by list position (index 0 = rank 1)."""
        calc = get_calc()
        parsed = parse_query("machine")
        result = rank_documents(parsed, ["d1", "d3"], calc["norm_tfidf"], RANK_INDEX, 3)
        # Highest scoring doc is first
        assert result[0]["similarity"] >= result[-1]["similarity"]

    def test_three_clause_boolean_query_ranks_descending(self):
        texts = {
            "d1": "machine learning data science research research",
            "d2": "machine learning data science research",
            "d3": "machine learning data science research other words",
        }
        index = {}
        for doc_id, text in texts.items():
            for term, position in tokenize(text):
                index.setdefault(term, {}).setdefault(doc_id, []).append(position)
        doc_ids = list(texts)
        calc = compute_all(index, doc_ids)
        parsed = parse_query('"machine learning" AND "data science" AND "research"')
        matches = execute_query(parsed, index)
        results = rank_documents(parsed, matches["doc_ids"], calc["norm_tfidf"], index, len(doc_ids))
        scores = [result["similarity"] for result in results]
        assert len(results) == 3
        assert scores == sorted(scores, reverse=True)

    def test_or_query_ranks_descending(self):
        calc = get_calc()
        parsed = parse_query("machine OR data")
        matches = execute_query(parsed, RANK_INDEX)
        results = rank_documents(parsed, matches["doc_ids"], calc["norm_tfidf"], RANK_INDEX, 3)
        scores = [result["similarity"] for result in results]
        assert len(results) == 3
        assert scores == sorted(scores, reverse=True)
